"""SovitsKit MIT zero-PyTorch native iGPU worker (ggml-vulkan GPT AR + OpenVINO 22L BERT/G2PW/SoVITS).

Private process protocol: identical JSONL stdin/stdout contract to python/worker.py.
Hard guarantee: zero torch, zero transformers, zero onnxruntime imports in process.
"""
import base64
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback

protocol = sys.stdout
DEFAULT_PAUSE_MS = 300


class RequestCancelled(BaseException):
    """Cooperative cancellation exception."""


class Playback:
    """Request-local playout clock, updated by the SDK in the control thread."""

    def __init__(self, urgent):
        self.urgent = urgent
        self.deadline = None
        self.last_render = 0.0
        self.coasting = False
        self.gate = None

    def report(self, buffered_ms):
        self.deadline = time.perf_counter() + buffered_ms / 1000
        gate = self.gate
        if buffered_ms < 1200 and gate is not None:
            gate.set()

    def defer(self, first, generation, duration, profile):
        # A slow first block needs the next tokens while the vocoder is busy.
        # A fast one keeps the existing uncontended first-PCM path.
        if first:
            if not self.urgent and generation < 0.40 * duration:
                return True
            profile["earlyOverlap"] = 1
            return False
        if self.deadline is None:
            return False
        remaining = self.deadline - time.perf_counter()
        # When well ahead, alternate the two stages to reduce peak contention.
        # Resume overlap before the queued audio runs out, or on a cost spike.
        if generation + self.last_render >= duration * 0.8 or remaining < 1.2:
            self.coasting = False
        # The live PCM player bounds its source queue at two seconds.
        elif remaining > 1.8:
            self.coasting = True
        if self.coasting:
            profile["serializedBlocks"] = profile.get("serializedBlocks", 0) + 1
        return self.coasting


def _process_rss_mib():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def emit(event, **fields):
    protocol.write(json.dumps(dict(event=event, **fields), ensure_ascii=False) + "\n")
    protocol.flush()


def assert_zero_torch_runtime():
    forbidden = [mod for mod in ("torch", "transformers", "onnxruntime") if mod in sys.modules]
    if forbidden:
        raise AssertionError(f"Zero-PyTorch native worker imported forbidden modules: {forbidden}")


def resolve_ov_threads(config):
    raw = config.get("ovThreads")
    if raw is None or raw == "":
        raw = config.get("threads")
    return max(1, int(raw or 4))


def resolve_gpt_prefill_device(config):
    pref = str(config.get("gptPrefillDevice") or "igpu").strip().lower()
    if pref not in ("igpu", "cpu"):
        raise ValueError(f"Unsupported gptPrefillDevice={pref!r}; expected 'igpu' or 'cpu'")
    return pref


def prepare_sentences(req, frontend, lang, default_ref, emotion_refs):
    """Keep explicit boundaries while allowing cut5 within each segment."""
    if "segments" in req:
        if any(key in req for key in ("text", "emotion", "pauseMs")):
            raise ValueError("segments cannot be combined with text, emotion or pauseMs")
        segments = req["segments"]
        if not isinstance(segments, list) or not 1 <= len(segments) <= 128:
            raise ValueError("Expected 1 to 128 segments")
    else:
        segments = [req]

    sentences = []
    for segment in segments:
        ref = default_ref
        if "emotion" in segment:
            label = segment["emotion"]
            if not isinstance(label, str) or label not in emotion_refs:
                raise ValueError("Unknown emotion reference")
            ref = emotion_refs[label]
        pause_ms = segment.get("pauseMs", DEFAULT_PAUSE_MS)
        if type(pause_ms) is not int or not 0 <= pause_ms <= 10000:
            raise ValueError("pauseMs must be an integer between 0 and 10000")
        clauses = frontend.pre_seg_text(segment["text"], language=lang, text_split_method="cut5")
        for index, text in enumerate(clauses):
            interval_ms = pause_ms if index == len(clauses) - 1 else DEFAULT_PAUSE_MS
            sentences.append((text, ref, interval_ms))
    return sentences


def trim_quiet_lead(pcm, sample_rate, keep_ms=0):
    """Remove at most 100 ms of near-silence before the first detected signal."""
    import numpy as np

    # Preserve 30 ms before even a weak consonant. Any one gate ends the
    # quiet interval. With no clear onset in the first 250 ms leave it intact.
    width = sample_rate // 200  # 5 ms
    count = min(50, pcm.size // width)
    frames = pcm[:count * width].astype(np.float32).reshape(count, width)
    active = np.flatnonzero(
        (np.max(np.abs(frames), axis=1) >= 32)
        | (np.mean(frames ** 2, axis=1) >= 100)
        | (np.mean(np.diff(frames, axis=1) ** 2, axis=1) >= 144)
    )
    if not active.size:
        return pcm
    # A short progressive block must still cover the next render and the
    # player's resampling delay. Keep quiet samples instead of waiting twice.
    removable = int((pcm.size * 1000 / sample_rate - keep_ms) // 5)
    skip = max(0, min(20, int(active[0]) - 6, removable))
    return pcm[skip * width:]


def startup_blocks(chunks, stride):
    """Feed two 6-token blocks, then 12, then the measured 18/24-token stride."""
    import numpy as np

    # Keep the native AR loop and its KV cache running. A final marker may
    # arrive on its own when EOS follows an exact multiple of six tokens.
    pending = []
    ramp = iter((1, 1, 2))
    target = next(ramp)
    for tokens, final in chunks:
        if tokens is not None:
            pending.append(tokens)
        if final or len(pending) >= target:
            if len(pending) > 1:
                yield np.concatenate(pending, axis=-1), final
            else:
                yield pending[0] if pending else None, final
            pending.clear()
            target = next(ramp, stride // 6)


def synthesize_sentence_streaming(
    *,
    ar_runner,
    sovits,
    all_phones,
    all_bert,
    sentence_phones,
    prompt_semantic,
    ge,
    ge512,
    seed,
    top_k,
    top_p,
    temperature,
    streaming=True,
    pipeline_overlap=True,
    overlap_length=2,
    min_chunk_length=16,
    fragment_interval=DEFAULT_PAUSE_MS / 1000,
    check_cancel=None,
    profile=None,
    prefill_fn=None,
    defer_overlap_after_first_chunk=False,
    fast_first_clause=False,
    fixed_chunk_frames=None,
    playback=None,
    progressive=False,
):
    """Stream mono PCM16 chunks for a single sentence with optional iGPU/CPU pipeline overlap.

    When pipeline_overlap=True and streaming=True:
      - Producer thread runs GgmlArRunner on the Vulkan iGPU, generating chunk k+1 tokens.
      - Main consumer thread runs OvSovitsNative, synthesizing chunk k waveform.
      - Separate deterministic RNGs ensure identical audio regardless of thread scheduling.
    """
    import numpy as np

    prof = profile if profile is not None else {}
    cancel_fn = check_cancel if check_cancel is not None else (lambda: None)
    sovits_rng = np.random.default_rng(int(seed) ^ 0x517CC1B7)

    upsample_rate = int(sovits.upsample_rate)
    overlap_size = int(math.ceil(overlap_length * upsample_rate))
    output_sr = int(sovits.sampling_rate)
    pause_samples = round(output_sr * fragment_interval)
    prefill_kw = {"prefill_fn": prefill_fn} if prefill_fn is not None else {}

    if not streaming:
        cancel_fn()
        t_ar0 = time.perf_counter()
        full_tokens = None
        for chunk, _is_final in ar_runner.generate_streaming(
            all_phones,
            all_bert,
            prompt_semantic,
            seed=seed,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            streaming=False,
            check_cancel=cancel_fn,
            **prefill_kw,
        ):
            if chunk is not None:
                full_tokens = chunk
        prof["gptPrefillMs"] = prof.get("gptPrefillMs", 0.0) + float(getattr(ar_runner, "last_prefill_ms", 0.0))
        prof["gptArMs"] = prof.get("gptArMs", 0.0) + (time.perf_counter() - t_ar0) * 1000.0
        cancel_fn()
        if full_tokens is None or full_tokens.size == 0:
            return
        t_s0 = time.perf_counter()
        audio, _, _ = sovits.decode_streaming(
            full_tokens,
            sentence_phones,
            ge,
            ge512,
            noise_scale=0.5,
            result_length=None,
            overlap_frames=None,
            rng=sovits_rng,
        )
        prof["sovitsMs"] = prof.get("sovitsMs", 0.0) + (time.perf_counter() - t_s0) * 1000.0
        pcm = sovits.audio_to_pcm16(audio)
        if pause_samples > 0:
            pad = np.zeros(pause_samples, dtype=np.int16)
            pcm = np.concatenate([pcm, pad], axis=0)
        yield output_sr, pcm
        return

    # A fixed stride bounds the wait for speech even without a natural pause.
    # Reusing block lengths also lets OpenVINO reuse the decoder's CPU kernels.
    if fixed_chunk_frames is None and fast_first_clause:
        fixed_chunk_frames = 21
    if progressive:
        import psutil
        psutil.cpu_percent()  # Begin the load sample on the rendering thread.

    def _ar_stream_iter(cancel):
        stride = fixed_chunk_frames if fixed_chunk_frames is not None else min_chunk_length
        chunks = ar_runner.generate_streaming(
            all_phones,
            all_bert,
            prompt_semantic,
            seed=seed,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            chunk_length=6 if progressive else stride,
            fixed_length_chunk=fixed_chunk_frames is not None,
            chunk_split_threshold=0.0,
            streaming=True,
            check_cancel=cancel,
            **prefill_kw,
        )
        return startup_blocks(chunks, stride) if progressive else chunks

    # Producer/consumer queue when dual-device pipeline overlap is enabled.
    if pipeline_overlap:
        chunk_q = queue.Queue(maxsize=1 if playback else 4)
        sentinel = object()
        producer_exc = []
        stop_producer = threading.Event()
        release_block = None

        def _producer_cancel():
            if stop_producer.is_set():
                raise RequestCancelled()
            cancel_fn()

        def _put_safe(item):
            while True:
                if stop_producer.is_set():
                    raise RequestCancelled()
                try:
                    chunk_q.put(item, timeout=0.05)
                    return
                except queue.Full:
                    _producer_cancel()

        def _producer():
            t_p0 = time.perf_counter()
            block_start = t_p0
            first = True
            try:
                if progressive and sys.platform == "win32":
                    # Only this short-lived thread feeds the iGPU. Give it one
                    # priority step over CPU batch work, without raising the
                    # OpenVINO thread pool or the rest of the process.
                    import ctypes
                    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel.GetCurrentThread.restype = ctypes.c_void_p
                    kernel.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
                    if not kernel.SetThreadPriority(kernel.GetCurrentThread(), 1):
                        raise ctypes.WinError(ctypes.get_last_error())
                for semantic_chunk, is_final in _ar_stream_iter(_producer_cancel):
                    wait = first and defer_overlap_after_first_chunk
                    if playback is not None and not is_final:
                        frames = semantic_chunk.size - (overlap_length if first else 0)
                        elapsed = time.perf_counter() - block_start
                        if progressive and first:
                            prof["firstDecodeMs"] = max(0, elapsed * 1000 - ar_runner.last_prefill_ms)
                        wait = playback.defer(wait, elapsed, frames * upsample_rate / output_sr, prof)
                    gate = threading.Event() if wait and not is_final else None
                    if playback is not None:
                        playback.gate = gate
                    _put_safe((semantic_chunk, is_final, gate))
                    if gate is not None:
                        while not gate.wait(timeout=0.05):
                            _producer_cancel()
                    first = False
                    block_start = time.perf_counter()
            except RequestCancelled:
                pass
            except BaseException as exc:
                producer_exc.append(exc)
            finally:
                prof["gptPrefillMs"] = prof.get("gptPrefillMs", 0.0) + float(getattr(ar_runner, "last_prefill_ms", 0.0))
                prof["gptArMs"] = prof.get("gptArMs", 0.0) + (time.perf_counter() - t_p0) * 1000.0
                # A busy decoder may leave the queue full. Never evict speech to signal EOF.
                while not stop_producer.is_set():
                    try:
                        chunk_q.put(sentinel, timeout=0.05)
                        break
                    except queue.Full:
                        continue

        prod_thread = threading.Thread(target=_producer, daemon=True, name="sovitskit-igpu-ar")
        prod_thread.start()

        def _iter_chunks():
            nonlocal release_block
            try:
                while True:
                    cancel_fn()
                    try:
                        item = chunk_q.get(timeout=0.05)
                    except queue.Empty:
                        if producer_exc:
                            raise producer_exc[0]
                        continue
                    if item is sentinel:
                        if producer_exc:
                            raise producer_exc[0]
                        break
                    tokens, final, release_block = item
                    yield tokens, final
            finally:
                stop_producer.set()
                if release_block is not None:
                    release_block.set()
                while not chunk_q.empty():
                    try:
                        chunk_q.get_nowait()
                    except queue.Empty:
                        break
                prod_thread.join(timeout=2.0)

        chunk_iter = _iter_chunks()
    else:
        release_block = None

        def _seq_iter():
            t_p0 = time.perf_counter()
            try:
                for item in _ar_stream_iter(cancel_fn):
                    yield item
            finally:
                prof["gptPrefillMs"] = prof.get("gptPrefillMs", 0.0) + float(getattr(ar_runner, "last_prefill_ms", 0.0))
                prof["gptArMs"] = prof.get("gptArMs", 0.0) + (time.perf_counter() - t_p0) * 1000.0

        chunk_iter = _seq_iter()

    is_first_chunk = True
    last_audio_chunk = None
    last_latent = None
    previous_tokens = []
    frame_mult = 2 if getattr(sovits, "semantic_frame_rate_hz", 25) == 25 else 1

    for semantic_tokens, is_final in chunk_iter:
        cancel_fn()
        if semantic_tokens is None:
            if last_audio_chunk is not None:
                tail = last_audio_chunk[-overlap_size:]
                yield output_sr, sovits.audio_to_pcm16(tail)
            break

        tok_arr = np.asarray(semantic_tokens, dtype=np.int64)
        if tok_arr.ndim == 1:
            tok_arr = tok_arr.reshape(1, -1)
        previous_tokens.append(tok_arr)
        cum_tokens = np.concatenate(previous_tokens, axis=-1) if len(previous_tokens) > 1 else tok_arr

        tok_len = int(tok_arr.shape[-1])
        if not is_first_chunk and tok_len < 10:
            eff_overlap_len = overlap_length + (10 - tok_len)
        else:
            eff_overlap_len = overlap_length

        t_s0 = time.perf_counter()
        audio_chunk, latent, _ = sovits.decode_streaming(
            cum_tokens,
            sentence_phones,
            ge,
            ge512,
            noise_scale=0.5,
            result_length=(tok_len + eff_overlap_len) if not is_first_chunk else None,
            overlap_frames=(last_latent[:, :, -eff_overlap_len * frame_mult :] if last_latent is not None else None),
            rng=sovits_rng,
        )
        render_seconds = time.perf_counter() - t_s0
        prof["sovitsMs"] = prof.get("sovitsMs", 0.0) + render_seconds * 1000.0
        if playback is not None:
            playback.last_render = render_seconds
            if progressive and is_first_chunk and not is_final:
                # The next six tokens overlap this render and never repeat
                # text processing or prefill. Only recurring work needs cover.
                prof["nextBlockMs"] = max(prof["firstDecodeMs"], render_seconds * 1000)
                prof["startupCpuPercent"] = psutil.cpu_percent()

        if eff_overlap_len > overlap_length:
            keep = int((overlap_length + tok_len) * upsample_rate)
            audio_chunk = audio_chunk[-keep:]

        audio_out = audio_chunk
        if is_first_chunk and not is_final:
            is_first_chunk = False
            audio_out = audio_out[:-overlap_size]
        elif is_first_chunk and is_final:
            is_first_chunk = False
        elif not is_first_chunk:
            merged = sovits.sola_merge(last_audio_chunk, audio_out, overlap_size)
            start_cut = last_audio_chunk.shape[0] - overlap_size
            audio_out = merged[start_cut:-overlap_size] if not is_final else merged[start_cut:]

        last_latent = latent
        last_audio_chunk = audio_chunk
        pcm_chunk = sovits.audio_to_pcm16(audio_out)
        if fast_first_clause and len(previous_tokens) == 1:
            keep_ms = 0
            if progressive and not is_final:
                # A busy CPU can delay both the second render and the player.
                # Cover the next render, the resampler and device callbacks.
                load = prof["startupCpuPercent"]
                margin = 100 if load >= 70 else 60 if load >= 40 else 40
                keep_ms = max(80, prof["nextBlockMs"] + margin)
            pcm_chunk = trim_quiet_lead(pcm_chunk, output_sr, keep_ms)
        if release_block is not None:
            release_block.set()
        yield output_sr, pcm_chunk

    if pause_samples > 0:
        yield output_sr, np.zeros(pause_samples, dtype=np.int16)


def main():
    started = time.perf_counter()
    config = json.loads(sys.stdin.readline())
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if config.get("ggmlDevice") == "cpu":
        # Let OpenVINO use the cores between GGML bursts without parking the
        # OpenMP team at every short matrix multiply in a decode step.
        os.environ.setdefault("KMP_BLOCKTIME", "1")
    if "VK_LOADER_LAYERS_DISABLE" not in os.environ:
        os.environ["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
    if config.get("ggmlBinDirectory") and "SOVITSKIT_GGML_BIN_DIR" not in os.environ:
        os.environ["SOVITSKIT_GGML_BIN_DIR"] = str(config["ggmlBinDirectory"])

    marker = os.environ.get("SOVITSKIT_START_MARKER")
    if marker:
        with open(marker, "x", encoding="utf8") as f:
            json.dump(dict(pid=os.getpid(), parentPid=os.getppid(), executable=sys.executable), f)

    python_dir = str(Path(__file__).resolve().parent)
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)

    tuning = None
    automatic_stride = "fixedChunkFrames" not in config
    ov_prefill = None
    ov_gpt_prefill_load_ms = 0.0

    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import openvino as ov
        from ggml_gpt import GgmlArRunner
        from ov_frontend import OvTextFrontend, load_reference_native
        from ov_sovits import OvSovitsNative

        core = ov.Core()
        cache_dir = config.get("ovCacheDirectory")
        if not cache_dir and config.get("stateDir"):
            cache_dir = str(Path(config["stateDir"]) / "cache" / "openvino")
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(cache_dir)})

        t_ref = time.perf_counter()
        default_ref = load_reference_native(config["referenceNativePath"])
        emotion_refs = {
            label: load_reference_native(path)
            for label, path in config.get("emotionReferences", {}).items()
        }
        ref_load_ms = (time.perf_counter() - t_ref) * 1000.0

        t_gpt = time.perf_counter()
        ar_runner = GgmlArRunner(config["ggmlGptDirectory"], config)
        ggml_gpt_load_ms = (time.perf_counter() - t_gpt) * 1000.0

        adapter = ar_runner.engine.adapter
        if adapter and config.get("autoTune", "eco") is not False:
            from igpu_tuning import calibrate
            tuning = calibrate(config, core, ar_runner, default_ref, adapter, synthesize_sentence_streaming)
            config.update(tuning["selected"])

        ov_threads = resolve_ov_threads(config)
        gpt_prefill_device = resolve_gpt_prefill_device(config)
        t_fe = time.perf_counter()
        frontend = OvTextFrontend(config["ovFrontendDirectory"], config, ov_core=core)
        ov_frontend_load_ms = (time.perf_counter() - t_fe) * 1000.0

        if gpt_prefill_device == "cpu":
            from ov_gpt_prefill import OvGptPrefill
            t_pf = time.perf_counter()
            ov_prefill = OvGptPrefill(config["ggmlGptDirectory"], config, ov_core=core)
            ov_prefill.warmup(seq_len=16, hidden_dim=int(getattr(ar_runner, "hidden_dim", 512)))
            ov_gpt_prefill_load_ms = (time.perf_counter() - t_pf) * 1000.0

        t_sov = time.perf_counter()
        sovits = OvSovitsNative(config["ovSovitsDirectory"], config, ov_core=core)
        ov_sovits_load_ms = (time.perf_counter() - t_sov) * 1000.0

    # Hard zero-PyTorch runtime invariant check before ready!
    assert_zero_torch_runtime()

    pipeline_overlap = bool(config.get("pipelineOverlap", True))
    dynamic = adapter is not None and config.get("dynamicScheduling", tuning is not None)
    ggml_modules = (
        ["gpt-transformer-step-24-layers", "gpt-embedding-predict-sampling"]
        if gpt_prefill_device == "cpu"
        else ["gpt-transformer-prefill", "gpt-transformer-step-24-layers", "gpt-embedding-predict-sampling"]
    )
    ov_modules = ["bert-22l", "g2pw", "sovits-acoustic-encoder-core", "sovits-flow-decoder"]
    if gpt_prefill_device == "cpu":
        ov_modules.append("gpt-prefill")
    requests_q = queue.Queue()
    controls = {}
    control_lock = threading.Lock()
    active_cancel = None

    def read_requests():
        try:
            for line in sys.stdin:
                if not line.strip():
                    continue
                msg = json.loads(line)
                if "cancel" in msg:
                    with control_lock:
                        control = controls.get(msg["cancel"])
                    if control is not None:
                        control[0].set()
                elif "playback" in msg:
                    with control_lock:
                        control = controls.get(msg["playback"])
                    if control is not None and control[1] is not None:
                        control[1].report(msg["bufferedMs"])
                else:
                    req_id = msg["id"]
                    if type(req_id) is not int or req_id < 1:
                        raise ValueError("Invalid request id")
                    flag = threading.Event()
                    clock = Playback(msg["_urgent"]) if dynamic and "_urgent" in msg else None
                    with control_lock:
                        controls[req_id] = (flag, clock)
                    requests_q.put((msg, flag, clock))
        except Exception as exc:
            requests_q.put(exc)
        finally:
            requests_q.put(None)

    def check_cancel():
        if active_cancel is not None and active_cancel.is_set():
            raise RequestCancelled()

    threading.Thread(target=read_requests, daemon=True, name="sovitskit-control").start()

    import importlib.metadata as metadata

    def pkg_ver(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "absent"

    emit(
        "ready",
        loadMs=(time.perf_counter() - started) * 1000.0,
        device=config["device"],
        zeroTorch=True,
        bertDevice="cpu",
        bertCpuDtype=frontend.bert_precision,
        g2pwDevice="cpu",
        onnxCpuOnly=True,
        ovBertPrecision=frontend.bert_precision,
        pipelineOverlap=pipeline_overlap,
        pid=os.getpid(),
        executable=sys.executable,
        prefix=sys.prefix,
        python=sys.version,
        packages={name: pkg_ver(name) for name in ("openvino", "numpy", "pypinyin", "jieba_fast", "psutil")},
        accelerationRequested=config.get("acceleration", "ggml-ov-native"),
        trtSpeakerLoadMs=0.0,
        trtGptLoadMs=0.0,
        trtSovitsLoadMs=0.0,
        ggmlGptLoadMs=ggml_gpt_load_ms,
        ovSovitsLoadMs=ov_sovits_load_ms,
        ovFrontendLoadMs=ov_frontend_load_ms,
        ovGptPrefillLoadMs=ov_gpt_prefill_load_ms,
        referenceLoadMs=ref_load_ms,
        igpuDevice=ar_runner.device_name,
        autoTune=tuning,
        dynamicScheduling=dynamic,
        fixedChunkFrames=config.get("fixedChunkFrames"),
        gptPrefillDevice=gpt_prefill_device,
        ovThreads=ov_threads,
        ovGptPrefillPrecision=(ov_prefill.precision if ov_prefill is not None else None),
        ovSovitsDevice=sovits.ov_device_pref,
        ovSovitsDeviceName=sovits.device_name,
        ovSovitsPrecision=sovits.precision,
        ggmlModules=ggml_modules,
        ovModules=ov_modules,
        trtModules=[],
        torchModules=[],
        rssMiB=_process_rss_mib(),
        flashAttention=bool(getattr(ar_runner, "using_flash_attn", False)),
        gpu=None,
    )

    try:
        while True:
            item = requests_q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            req, active_cancel, playback = item

            ar_runner.prefill_calls = 0
            ar_runner.step_calls = 0
            ar_runner.fallback_calls = 0
            sovits.calls = 0
            sovits.fallback_calls = 0
            if ov_prefill is not None:
                ov_prefill.calls = 0
                ov_prefill.last_ms = 0.0
                ov_prefill.total_ms = 0.0
            profile = dict(frontendMs=0.0, bertMs=0.0, gptPrefillMs=0.0, gptArMs=0.0, sovitsMs=0.0)
            if playback is not None:
                profile.update(earlyOverlap=0, serializedBlocks=0)

            was_cancelled = False
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    check_cancel()
                    lang = req.get("language", "zh")
                    streaming = bool(req.get("streaming", False))
                    seed = int(req.get("seed", 9001))
                    top_k = int(req.get("topK", 5))
                    top_p = float(req.get("topP", 0.8))
                    temperature = float(req.get("temperature", 0.7))

                    t_seg = time.perf_counter()
                    sentences = prepare_sentences(req, frontend, lang, default_ref, emotion_refs)
                    profile["frontendMs"] += (time.perf_counter() - t_seg) * 1000.0

                    if not sentences:
                        emit(
                            "pcm",
                            id=req["id"],
                            sampleRate=int(sovits.sampling_rate),
                            data=base64.b64encode(np.zeros(int(sovits.sampling_rate), dtype="<i2").tobytes()).decode("ascii"),
                        )
                    else:
                        for idx, (sent, ref, pause_ms) in enumerate(sentences):
                            check_cancel()
                            sent_prefill_fn = ov_prefill
                            if idx == 0:
                                phones, bert_feat, _norm, timings = frontend.segment_and_extract(sent, language=lang)
                                # Launch prefetch AFTER clause 0 completes (and after CPU prefill when using hybrid prefill)
                                # so background G2PW/BERT never contends with clause 0's TTFA critical path.
                                if pipeline_overlap and len(sentences) > 1:
                                    rest = [text for text, _, _ in sentences[1:]]
                                    if ov_prefill is None:
                                        frontend.prefetch_texts(rest, language=lang)
                                    else:
                                        def _deferred_prefetch_prefill(xy_pos, xy_mask, _pf=ov_prefill, _rest=rest, _lang=lang):
                                            res = _pf(xy_pos, xy_mask)
                                            frontend.prefetch_texts(_rest, language=_lang)
                                            return res
                                        sent_prefill_fn = _deferred_prefetch_prefill
                            else:
                                phones, bert_feat, _norm, timings = frontend.get_prefetched_or_extract(sent, language=lang)
                            profile["frontendMs"] += timings["frontendMs"]
                            profile["bertMs"] += timings["bertMs"]
                            if not phones:
                                continue

                            sent_phones = np.asarray(phones, dtype=np.int64)
                            all_phones = np.concatenate([ref["ref_phones"], sent_phones], axis=0)
                            all_bert = np.concatenate([ref["ref_bert"], bert_feat], axis=1)

                            for sr, pcm in synthesize_sentence_streaming(
                                ar_runner=ar_runner,
                                sovits=sovits,
                                all_phones=all_phones,
                                all_bert=all_bert,
                                sentence_phones=sent_phones,
                                prompt_semantic=ref["prompt_semantic"],
                                ge=ref["ge"],
                                ge512=ref["ge512"],
                                seed=seed,
                                top_k=top_k,
                                top_p=top_p,
                                temperature=temperature,
                                streaming=streaming,
                                pipeline_overlap=pipeline_overlap,
                                fragment_interval=pause_ms / 1000,
                                check_cancel=check_cancel,
                                profile=profile,
                                prefill_fn=sent_prefill_fn,
                                fast_first_clause=(idx == 0 and streaming and config.get("fastFirstClause", False)),
                                fixed_chunk_frames=config.get("fixedChunkFrames"),
                                playback=playback,
                                progressive=bool(idx == 0 and playback and pipeline_overlap and tuning
                                                 and automatic_stride and config["fixedChunkFrames"] in (18, 24)),
                                defer_overlap_after_first_chunk=(idx == 0 and streaming and pipeline_overlap),
                            ):
                                check_cancel()
                                if pcm.dtype.kind != "i" or pcm.dtype.itemsize != 2 or pcm.ndim != 1:
                                    raise RuntimeError("Expected mono PCM16")
                                if pcm.size == 0:
                                    continue
                                next_block_ms = profile.pop("nextBlockMs", None)
                                emit(
                                    "pcm",
                                    id=req["id"],
                                    sampleRate=int(sr),
                                    nextBlockMs=next_block_ms,
                                    startupCpuPercent=profile["startupCpuPercent"] if next_block_ms is not None else None,
                                    pause=bool(playback and pcm.size == round(sr * pause_ms / 1000) and not np.any(pcm)),
                                    data=base64.b64encode(pcm.astype("<i2", copy=False).tobytes()).decode("ascii"),
                                )
                except RequestCancelled:
                    was_cancelled = True
                finally:
                    frontend.clear_prefetch()
                    with control_lock:
                        controls.pop(req["id"], None)

            if was_cancelled:
                emit("cancelled", id=req["id"])
                continue

            ov_prefill_calls = int(ov_prefill.calls if ov_prefill is not None else 0)
            profile.update(
                ggmlGptPrefillCalls=int(ar_runner.prefill_calls),
                ggmlGptStepCalls=int(ar_runner.step_calls),
                ggmlGptFallbackCalls=int(ar_runner.fallback_calls),
                ovGptPrefillCalls=ov_prefill_calls,
                ovSovitsCalls=int(sovits.calls),
                ovSovitsFallbackCalls=int(sovits.fallback_calls),
            )
            accel_calls = int(ar_runner.prefill_calls + ov_prefill_calls + ar_runner.step_calls + sovits.calls)
            emit(
                "done",
                id=req["id"],
                zeroTorch=True,
                referenceFeatures=dict(status="native-preloaded", identityMs=0.0, buildMs=0.0, loadMs=0.0, reason=None),
                graphState=None,
                accelerationRequested=config.get("acceleration", "ggml-ov-native"),
                accelerationUsed="ggml-ov-native",
                accelerationSetupMs=0.0,
                accelerationCalls=accel_calls,
                trtSpeakerCalls=0,
                trtSpeakerFallbackCalls=0,
                fallbackReason=None,
                speakerEmbeddingCalls=0,
                speakerEmbeddingMs=0.0,
                speakerEmbeddingCacheHits=0,
                profile=profile,
                igpuDevice=ar_runner.device_name,
                gptPrefillDevice=gpt_prefill_device,
                ovThreads=ov_threads,
                ovSovitsDevice=sovits.ov_device_pref,
                ovSovitsPrecision=sovits.precision,
                ovBertPrecision=frontend.bert_precision,
                pipelineOverlap=pipeline_overlap,
                rssMiB=_process_rss_mib(),
                torchPeakAllocatedBytes=None,
                torchAllocatedDeltaBytes=None,
                torchReservedBytes=None,
                torchAllocatedBytes=None,
            )
    finally:
        frontend.close()
        if ov_prefill is not None:
            ov_prefill.close()
        sovits.close()
        ar_runner.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit("error", message=str(exc))
        sys.exit(1)
