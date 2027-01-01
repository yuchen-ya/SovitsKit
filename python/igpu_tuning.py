"""First-start calibration for the native iGPU worker. No playback or external services."""
from contextlib import ExitStack, closing
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import tempfile
import time


def candidates(config, cpu_count, cpu_prefill, gpu_acoustics):
    """Keep GPT decode pinned to the integrated Vulkan device in every trial."""
    cap = min(config.get("ovThreads") or config["threads"], cpu_count, 8)
    threads = sorted({min(2, cap), min(4, (cap + 2) // 2), cap})
    frames = [config["fixedChunkFrames"]] if "fixedChunkFrames" in config else [18, 24]
    for device in (["cpu", "gpu"] if gpu_acoustics else ["cpu"]):
        for n in threads:
            for prefill in (["igpu", "cpu"] if cpu_prefill else ["igpu"]):
                for stride in frames:
                    plan = dict(ggmlDevice="igpu", ovThreads=n, gptPrefillDevice=prefill,
                                ovSovitsDevice=device, fixedChunkFrames=stride)
                    if device == "gpu":
                        plan["ovSovitsPrecision"] = "f32"
                    yield plan


def select_profiles(trials):
    """Prioritize uninterrupted playback, then optimize within the usable set."""
    stable = [t for t in trials if not t["underrun"] and t["rtf"] < 1]
    if not stable:
        fastest = min(trials, key=lambda t: (t["underrun"], t["rtf"], t["firstPcmMs"]))
        return {mode: fastest for mode in ("eco", "balanced", "latency")}, False

    latency = min(stable, key=lambda t: (t["firstPcmMs"], t["cpuPerAudioSecond"]))
    minimum_cpu = min(t["cpuPerAudioSecond"] for t in stable)
    # A short CPU-time sample is noisy. When costs are within 5%, leave more
    # threads available to other applications instead of favoring a wider team.
    near_minimum = [t for t in stable if t["cpuPerAudioSecond"] <= minimum_cpu * 1.05]
    eco = min(near_minimum, key=lambda t: (t["settings"]["ovThreads"], t["cpuPerAudioSecond"], t["firstPcmMs"]))
    balanced = min(stable, key=lambda t: (t["firstPcmMs"] / latency["firstPcmMs"]
                                         + t["cpuPerAudioSecond"] / minimum_cpu))
    return dict(eco=eco, balanced=balanced, latency=latency), True


def _measure(synthesize, ar, ref, frontend, sovits, prefill, config):
    import numpy as np

    def run(text):
        start = time.perf_counter()
        phones, bert, _, _ = frontend.segment_and_extract(text, language="zh")
        stream = synthesize(
            ar_runner=ar, sovits=sovits, prompt_semantic=ref["prompt_semantic"],
            all_phones=np.concatenate((ref["ref_phones"], phones)),
            all_bert=np.concatenate((ref["ref_bert"], bert), axis=1),
            sentence_phones=np.asarray(phones, dtype=np.int64), ge=ref["ge"], ge512=ref["ge512"],
            seed=9001, top_k=5, top_p=0.8, temperature=0.7, prefill_fn=prefill,
            fixed_chunk_frames=config["fixedChunkFrames"], fragment_interval=0,
            pipeline_overlap=config.get("pipelineOverlap", True),
            defer_overlap_after_first_chunk=config.get("pipelineOverlap", True),
            fast_first_clause=config.get("fastFirstClause", False),
        )
        audio = 0.0
        first = None
        underrun = False
        audible = False
        for rate, pcm in stream:
            if not pcm.size:
                continue
            elapsed = time.perf_counter() - start
            if first is None:
                first = elapsed
            elif elapsed > first + audio:
                underrun = True
            audio += pcm.size / rate
            audible = audible or bool(np.any(pcm))
        if not audible or sovits.fallback_calls or ar.fallback_calls:
            raise RuntimeError("Native calibration produced silence or used fallback")
        return first, audio, (time.perf_counter() - start) / audio, underrun

    short = "请把桌上的水杯递给我。"
    run(short)
    start_cpu = time.process_time()
    runs = [run(short), run("今天下午的会议改到三点举行。")]
    cpu_seconds = time.process_time() - start_cpu
    first, audio, rtf, underrun = zip(*runs)
    return dict(firstPcmMs=round(sum(first) * 1000 / len(first), 2),
                cpuPerAudioSecond=round(cpu_seconds / sum(audio), 5),
                rtf=round(max(rtf), 5), underrun=any(underrun))


def benchmark(config, core, ar, ref, synthesize, plans):
    from ov_frontend import OvTextFrontend
    from ov_gpt_prefill import OvGptPrefill
    from ov_sovits import OvSovitsNative

    trials = []
    errors = []
    # Release temporary models between thread counts. The resident GGML engine
    # is shared, so no competing Vulkan worker can affect candidate ordering.
    for (device, _), group in groupby(plans, lambda p: (p["ovSovitsDevice"], p["ovThreads"])):
        group = list(group)
        cfg = {**config, **group[0]}
        with ExitStack() as stack:
            frontend = stack.enter_context(closing(OvTextFrontend(cfg["ovFrontendDirectory"], cfg, ov_core=core)))
            try:
                sovits = stack.enter_context(closing(OvSovitsNative(cfg["ovSovitsDirectory"], cfg, ov_core=core)))
            except RuntimeError as exc:
                if device != "gpu":
                    raise
                errors.append(f"iGPU acoustic compilation: {exc}")
                break
            prefill = None
            for plan in group:
                use_cpu = plan["gptPrefillDevice"] == "cpu"
                if use_cpu and prefill is None:
                    prefill = stack.enter_context(closing(OvGptPrefill(cfg["ggmlGptDirectory"], cfg, ov_core=core)))
                try:
                    metrics = _measure(synthesize, ar, ref, frontend, sovits, prefill if use_cpu else None,
                                       {**cfg, **plan})
                except RuntimeError as exc:
                    if device != "gpu":
                        raise
                    errors.append(f"iGPU acoustic inference: {exc}")
                    break
                trials.append(dict(settings=plan, **metrics))
            if errors:
                # A failing GPU shape invalidates earlier trials on the same device.
                break
    if errors:
        trials = [t for t in trials if t["settings"]["ovSovitsDevice"] == "cpu"]
    return trials, errors


def _acoustic_gpu(core, adapter):
    # Only probe the officially supported Intel GPU path. Third-party OpenCL
    # drivers can enumerate a device yet produce unstable vocoder output.
    from ov_sovits import resolve_ov_device
    if adapter["vendor"] != 0x8086:
        return None
    try:
        device = resolve_ov_device(core, "gpu", config_device="igpu")
        kind = str(core.get_property(device, "DEVICE_TYPE")).split(".")[-1]
        name = str(core.get_property(device, "FULL_DEVICE_NAME"))
    except RuntimeError:
        return None
    return name if kind == "INTEGRATED" and "intel" in name.lower() else None


def _fingerprint(config, core, ar, adapter, affinity, gpu, plans):
    import openvino as ov
    from ggml_gpt import resolve_ggml_paths

    def stamp(file):
        info = file.stat()
        return [str(file), info.st_size, info.st_mtime_ns]

    ref = Path(config["referenceNativePath"])
    dll, binaries = resolve_ggml_paths(config)
    return dict(
        version=2, cpu=str(core.get_property("CPU", "FULL_DEVICE_NAME")), affinity=affinity,
        igpu=adapter, acousticGpu=gpu, openvino=ov.__version__, flashAttention=ar.using_flash_attn,
        runtime=[stamp(dll), stamp(binaries / "ggml-vulkan.dll")],
        gpt=ar.manifest["weightsSha256"], gptAux=ar.manifest["auxSha256"],
        prefill=ar.manifest.get("prefillOnnxSha256") or ar.manifest.get("prefillSha256"),
        frontend=stamp(Path(config["ovFrontendDirectory"]) / "manifest.json"),
        sovits=stamp(Path(config["ovSovitsDirectory"]) / "manifest.json"),
        reference=stamp(ref / "reference_native.npz" if ref.is_dir() else ref),
        options={k: config.get(k) for k in ("threads", "pipelineOverlap", "ovBertPrecision",
                                           "ovSovitsPrecision", "fastFirstClause")}, plans=plans,
    )


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with out:
            json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(out.name, path)
    finally:
        Path(out.name).unlink(missing_ok=True)


def calibrate(config, core, ar, ref, adapter, synthesize):
    import psutil
    from ggml_gpt import GGSV_Q8_0_VERSION

    start = time.perf_counter()
    mode = config.get("autoTune", "eco")
    affinity = psutil.Process().cpu_affinity()
    gpu = _acoustic_gpu(core, adapter)
    manifest = ar.manifest
    onnx = ar.directory / (manifest.get("prefillOnnxFile") or manifest.get("prefillFile") or "prefill.onnx")
    cpu_prefill = manifest.get("formatVersion") == GGSV_Q8_0_VERSION or (
        bool(manifest.get("prefillOnnxSha256") or manifest.get("prefillSha256")) and onnx.is_file()
    )
    plans = list(candidates(config, len(affinity), cpu_prefill, gpu))
    key = _fingerprint(config, core, ar, adapter, affinity, gpu, plans)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]
    path = Path(config["stateDir"]) / "cache" / "igpu-tuning" / f"{digest}.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        saved = None
    # A local cache entry cannot add arbitrary options, select a discrete GPU
    # or override paths. Only accept a complete plan in today's candidate set.
    if (isinstance(saved, dict) and saved.get("key") == key and isinstance(saved.get("profiles"), dict)
            and saved["profiles"].get(mode) in plans):
        status = "cached"
    else:
        trials, errors = benchmark(config, core, ar, ref, synthesize, plans)
        winners, realtime = select_profiles(trials)
        saved = dict(key=key, trials=trials, errors=errors,
                     profiles={k: v["settings"] for k, v in winners.items()})
        status = "measured" if realtime else "limited"
        if realtime:
            _save(path, saved)
    selected = saved["profiles"][mode]
    return dict(mode=mode, status=status, selected=selected, path=str(path) if status != "limited" else None,
                elapsedMs=round((time.perf_counter() - start) * 1000, 1))
