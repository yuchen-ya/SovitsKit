"""MIT OpenVINO bridge for pinned MIT GPT-SoVITS acoustic inference.

Reuses SynthesizerTrn modules directly on CPU/iGPU without CUDA or TensorRT.
Streaming crop/crossfade, noise generation and statistics projection stay Torch.
"""
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

ENCODER_MAX_FRAMES = 512
FLOW_DECODER_MAX_FRAMES = 160
GRAPH_VERSION = "ov-sovits-streaming-cores-v1"
REQUIRED_MODELS = ("encoder.onnx", "flow_decoder.onnx")
AUX_FILENAME = "sovits_aux.npz"
UPSTREAM_SOURCES = ("models.py", "modules.py", "attentions.py", "commons.py")
VALID_PRECISIONS = ("f32", "bf16")
VALID_DEVICES = ("cpu", "gpu")


class OvCacheCompatibilityError(RuntimeError):
    """Raised when an OpenVINO SoVITS artifact directory is invalid or stale."""


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_ov_threads(config):
    raw = config.get("ovThreads")
    if raw is None or raw == "":
        raw = config.get("threads")
    return max(1, int(raw or 4))


def identity(config, graph_version=GRAPH_VERSION, flow_decoder_max_frames=FLOW_DECODER_MAX_FRAMES):
    root = Path(config["source"]) / "GPT_SoVITS" / "module"
    return dict(
        weights=sha256(config["models"]["sovits"]),
        sources={name: sha256(root / name) for name in UPSTREAM_SOURCES},
        graphVersion=graph_version,
        flowDecoderMaxFrames=int(flow_decoder_max_frames),
    )


def resolve_ov_device(core, ov_dev_pref="cpu", config_device="igpu"):
    """Select OpenVINO execution device while preventing discrete NVIDIA GPU usage in iGPU mode."""
    pref = str(ov_dev_pref or "cpu").strip().lower()
    if pref not in VALID_DEVICES:
        raise ValueError(f"Unsupported ovSovitsDevice: {pref!r}; expected one of {VALID_DEVICES}")
    if pref == "cpu":
        return "CPU"

    available = list(core.available_devices)
    gpu_devices = [d for d in available if d == "GPU" or d.startswith("GPU.")]
    if not gpu_devices:
        raise RuntimeError("OpenVINO GPU requested but no GPU device is available")

    discrete_tokens = ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "dg2", "arc a", "(dgpu)")
    integrated_tokens = ("(igpu)", "igpu", "integrated", "radeon(tm) graphics", "gfx1036", "uhd", "iris")

    integrated = []
    non_discrete = []
    for dev in gpu_devices:
        dev_type = ""
        full_name = ""
        try:
            dev_type = str(core.get_property(dev, "DEVICE_TYPE")).upper()
        except Exception:
            pass
        try:
            full_name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
        except Exception:
            full_name = dev
        low_name = full_name.lower()
        is_discrete = "DISCRETE" in dev_type or any(tok in low_name for tok in discrete_tokens)
        is_integrated = "INTEGRATED" in dev_type or any(tok in low_name for tok in integrated_tokens)
        if is_integrated and not is_discrete:
            integrated.append(dev)
        elif not is_discrete:
            non_discrete.append(dev)

    if integrated:
        return integrated[0]
    if str(config_device) == "igpu":
        raise RuntimeError(
            "OpenVINO GPU requested in igpu mode, but no integrated GPU device was found; refusing discrete GPU"
        )
    if non_discrete:
        return non_discrete[0]
    return gpu_devices[0]


def _ov_element_to_np_dtype(element_type):
    import numpy as np
    text = str(element_type).lower()
    if "f16" in text or "float16" in text:
        return np.float16
    if "i64" in text or "int64" in text:
        return np.int64
    if "i32" in text or "int32" in text:
        return np.int32
    if "bool" in text:
        return np.bool_
    return np.float32


def _to_numpy(value, np_dtype):
    import numpy as np
    import torch
    if torch.is_tensor(value):
        arr = value.detach()
        if arr.device.type != "cpu":
            arr = arr.cpu()
        arr = arr.contiguous().numpy()
    else:
        arr = np.asarray(value)
    if arr.dtype != np_dtype:
        arr = arr.astype(np_dtype, copy=False)
    return np.ascontiguousarray(arr)


def _clear_module_weights(module):
    """Release parameter/buffer storage from a PyTorch module tree."""
    if module is None:
        return
    for sub in module.modules():
        for name in list(sub._parameters.keys()):
            sub._parameters[name] = None
        for name in list(sub._buffers.keys()):
            sub._buffers[name] = None


class _OvCompiledRunner:
    """Thin reusable OpenVINO InferRequest wrapper returning owned Torch CPU tensors."""

    def __init__(self, compiled_model):
        self.compiled_model = compiled_model
        self.infer_request = compiled_model.create_infer_request()
        self.input_dtypes = {}
        for inp in compiled_model.inputs:
            self.input_dtypes[inp.any_name] = _ov_element_to_np_dtype(inp.element_type)
        self.output_ports = {out.any_name: out for out in compiled_model.outputs}
        self.calls = 0

    def __call__(self, inputs):
        import numpy as np
        import torch
        feed = {name: _to_numpy(inputs[name], dtype) for name, dtype in self.input_dtypes.items()}
        raw = self.infer_request.infer(feed)
        self.calls += 1
        return {name: torch.from_numpy(np.array(raw[port], copy=True)) for name, port in self.output_ports.items()}


class OvSovitsModules:
    """OpenVINO-accelerated SoVITS acoustic encoder and fused flow+decoder."""

    def __init__(self, directory, config, model, core=None):
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
            raise OvCacheCompatibilityError(f"Missing or unreadable OpenVINO SoVITS manifest: {exc}") from exc

        expected_id = identity(config, graph_version=GRAPH_VERSION)
        if not manifest.get("validated") or manifest.get("identity") != expected_id:
            raise OvCacheCompatibilityError(
                "OpenVINO SoVITS manifest identity mismatch or unvalidated; rebuild locally with prepare-ov-sovits"
            )

        models_map = manifest.get("models")
        if not isinstance(models_map, dict):
            raise OvCacheCompatibilityError("OpenVINO SoVITS manifest missing 'models' checksum map")
        for req_name in REQUIRED_MODELS:
            if req_name not in models_map:
                raise OvCacheCompatibilityError("Missing required ONNX model in manifest: " + req_name)
            model_path = directory / req_name
            if not model_path.is_file():
                raise OvCacheCompatibilityError("Missing required ONNX model file: " + req_name)
            if sha256(model_path) != models_map[req_name]:
                raise OvCacheCompatibilityError(f"OpenVINO SoVITS ONNX checksum mismatch for {req_name}; rebuild locally")

        precision = str(config.get("ovSovitsPrecision") or "f32").strip().lower()
        if precision not in VALID_PRECISIONS:
            raise ValueError(f"Unsupported ovSovitsPrecision: {precision!r}; expected one of {VALID_PRECISIONS}")
        ov_dev_pref = str(config.get("ovSovitsDevice") or "cpu").strip().lower()
        if ov_dev_pref not in VALID_DEVICES:
            raise ValueError(f"Unsupported ovSovitsDevice: {ov_dev_pref!r}; expected one of {VALID_DEVICES}")

        if core is None:
            import openvino as ov
            core = ov.Core()

        cache_dir = config.get("ovCacheDirectory")
        if not cache_dir and config.get("stateDir"):
            cache_dir = str(Path(config["stateDir"]) / "cache" / "openvino")
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(cache_dir)})

        ov_device = resolve_ov_device(core, ov_dev_pref, config_device=config.get("device", "igpu"))
        compile_cfg = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": precision,
        }
        ov_threads = resolve_ov_threads(config)
        if ov_device == "CPU":
            compile_cfg["INFERENCE_NUM_THREADS"] = str(ov_threads)

        try:
            full_name = str(core.get_property(ov_device, "FULL_DEVICE_NAME")).strip()
        except Exception:
            full_name = ov_device

        # Dynamic shapes outperform static buckets in OpenVINO on compile time,
        # latency, memory footprint, and numeric accuracy (zero boundary padding bleed).
        enc_model = core.read_model(str(directory / "encoder.onnx"))
        fd_model = core.read_model(str(directory / "flow_decoder.onnx"))
        enc_compiled = core.compile_model(enc_model, ov_device, compile_cfg)
        fd_compiled = core.compile_model(fd_model, ov_device, compile_cfg)

        self.core = core
        self.ov_device = ov_device
        self.ov_device_pref = ov_dev_pref
        self.ov_threads = ov_threads
        self.device_name = full_name
        self.precision = precision
        self.compile_config = dict(compile_cfg)
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.fused_flow_decoder = True
        self.flow_decoder_max_frames = int(
            manifest.get("identity", {}).get("flowDecoderMaxFrames", FLOW_DECODER_MAX_FRAMES)
        )
        self.runners = {
            "encoder": _OvCompiledRunner(enc_compiled),
            "flow_decoder": _OvCompiledRunner(fd_compiled),
        }
        self.calls = 0
        self.encoder_calls = 0
        self.flow_decoder_calls = 0
        self.fallback_calls = 0
        self._window_cache = {}
        self._weights_released = False
        self.released_modules = []

        enc = model.enc_p
        self._orig_enc = enc.forward
        self._orig_flow = model.flow.forward
        self._orig_dec = model.dec.forward

        def encoder(
            y,
            y_lengths,
            text,
            text_lengths,
            ge,
            speed=1,
            test=None,
            result_length=None,
            overlap_frames=None,
            padding_length=None,
        ):
            import torch
            in_range = (
                y.shape[0] == 1
                and 16 <= y.shape[2] <= ENCODER_MAX_FRAMES
                and 1 <= text.shape[1] <= 256
                and speed == 1
                and test is None
                and not padding_length
            )
            if not in_range:
                if self._orig_enc is not None:
                    self.fallback_calls += 1
                    return self._orig_enc(
                        y, y_lengths, text, text_lengths, ge, speed, test, result_length, overlap_frames, padding_length
                    )
                if not (y.shape[0] == 1 and y.shape[2] >= 1 and text.shape[1] >= 1 and speed == 1 and test is None and not padding_length):
                    raise RuntimeError("SoVITS encoder fallback requested after PyTorch weights were released")

            out = self.runners["encoder"](dict(y=y, text=text, ge=ge))
            x = out["encoded"]
            mask = out["mask"]
            if result_length is not None:
                x = x[:, :, -result_length:]
                mask = mask[:, :, -result_length:]
            if x.device != y.device or x.dtype != y.dtype:
                x = x.to(device=y.device, dtype=y.dtype)
            if mask.device != y.device or mask.dtype != y.dtype:
                mask = mask.to(device=y.device, dtype=y.dtype)
            # Same overlap operation as pinned MIT TextEncoder.forward.
            if overlap_frames is not None:
                n = overlap_frames.shape[-1]
                win_key = (n, y.device, x.dtype)
                win_pair = self._window_cache.get(win_key)
                if win_pair is None:
                    window = torch.sin(
                        torch.arange(n * 2, device=y.device, dtype=torch.float32) * torch.pi / (n * 2)
                    ).to(x.dtype)
                    win_pair = (window[:n].view(1, 1, -1), window[n:].view(1, 1, -1))
                    self._window_cache[win_key] = win_pair
                x[:, :, :n] = win_pair[0] * x[:, :, :n] + win_pair[1] * overlap_frames.to(device=y.device, dtype=x.dtype)
            stats = enc.proj(x) * mask
            mean, logs = torch.split(stats, enc.out_channels, dim=1)
            self.calls += 1
            self.encoder_calls += 1
            return x, mean, logs, mask, x, mask

        def flow_decoder(z_p, y_mask, ge):
            in_range = ge is not None and z_p.shape[0] == 1 and 8 <= z_p.shape[2] <= self.flow_decoder_max_frames
            if not in_range:
                if self._orig_flow is not None and self._orig_dec is not None:
                    self.fallback_calls += 1
                    z = self._orig_flow(z_p, y_mask, g=ge, reverse=True)
                    return self._orig_dec((z * y_mask)[:, :, :], g=ge)
                if not (ge is not None and z_p.shape[0] == 1 and z_p.shape[2] >= 1):
                    raise RuntimeError("SoVITS flow_decoder fallback requested after PyTorch weights were released")

            out = self.runners["flow_decoder"](dict(latent=z_p, mask=y_mask, ge=ge))["audio"]
            self.calls += 1
            self.flow_decoder_calls += 1
            if out.device != z_p.device or out.dtype != z_p.dtype:
                out = out.to(device=z_p.device, dtype=z_p.dtype)
            return out

        enc.forward = encoder
        model._flow_and_decode = flow_decoder

    def release_replaced_torch_weights(self, model):
        """Free redundant PyTorch enc_p (except proj), flow, and dec weights to reduce RSS."""
        import torch
        if self._weights_released:
            return list(self.released_modules)
        released = []
        enc_p = getattr(model, "enc_p", None)
        if isinstance(enc_p, torch.nn.Module):
            for name, child in list(enc_p.named_children()):
                if name == "proj":
                    continue
                _clear_module_weights(child)
                setattr(enc_p, name, None)
                released.append("vits.enc_p." + name)
            if hasattr(enc_p, "_text_cache") and isinstance(enc_p._text_cache, dict):
                enc_p._text_cache.clear()
        for attr in ("flow", "dec"):
            part = getattr(model, attr, None)
            if isinstance(part, torch.nn.Module):
                _clear_module_weights(part)
                setattr(model, attr, None)
                released.append("vits." + attr)
        # Drop bound-method references so freed modules are actually garbage-collected.
        self._orig_enc = None
        self._orig_flow = None
        self._orig_dec = None
        self._weights_released = True
        self.released_modules = released
        gc.collect()
        return released

    def close(self):
        self.runners.clear()
        self._window_cache.clear()
        self.core = None


# ---------------------------------------------------------------------------
# Zero-PyTorch Pure-NumPy SoVITS Native Path (Round 2: ggml-ov-native)
# ---------------------------------------------------------------------------
_SOLA_HANN_CACHE = {}


def _hann_window_periodic_np(length):
    """Matches torch.hann_window(length) (periodic Hann window) in float32 NumPy."""
    import numpy as np
    win = _SOLA_HANN_CACHE.get(length)
    if win is None:
        n = np.arange(length, dtype=np.float32)
        win = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(length))).astype(np.float32)
        _SOLA_HANN_CACHE[length] = win
    return win


def sola_merge_np(prev_audio, next_audio, overlap_len, search_len=320):
    """Pure-NumPy SOLA crossfade matching upstream TTS.sola_algorithm."""
    import numpy as np
    f1 = np.asarray(prev_audio, dtype=np.float32).reshape(-1)
    f2 = np.asarray(next_audio, dtype=np.float32).reshape(-1)
    if overlap_len <= 0 or f1.shape[0] < overlap_len or f2.shape[0] < overlap_len:
        return np.concatenate([f1, f2], axis=0)

    w1 = f1[-overlap_len:]
    max_search = min(int(search_len), f2.shape[0] - overlap_len)
    if max_search <= 0:
        idx = 0
    else:
        w2 = f2[: overlap_len + max_search]
        corr_norm = np.correlate(w2, w1, mode="valid")
        w2_sq = w2 * w2
        cs = np.empty(w2_sq.shape[0] + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(w2_sq, dtype=np.float64, out=cs[1:])
        corr_den = (cs[overlap_len:] - cs[:-overlap_len]).astype(np.float32) + 1e-8
        idx = int(np.argmax(corr_norm / np.sqrt(corr_den)))

    head = f1[:-overlap_len]
    f2_shifted = f2[idx:].copy()
    win = _hann_window_periodic_np(overlap_len * 2)
    f2_shifted[:overlap_len] = win[:overlap_len] * f2_shifted[:overlap_len] + win[overlap_len:] * f1[-overlap_len:]
    return np.concatenate([head, f2_shifted], axis=0)


def audio_to_pcm16_np(audio_f32):
    """Exact pure-NumPy peak normalization + PCM16 quantization matching TTS.audio_postprocess."""
    import numpy as np
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int16)
    max_val = float(np.max(np.abs(arr)))
    if max_val > 1.0:
        arr = arr / max_val
    return np.asarray(arr * 32768.0, dtype=np.int16)


class _OvNumpyRunner:
    """Zero-PyTorch OpenVINO InferRequest wrapper using pure NumPy arrays."""

    def __init__(self, compiled_model):
        self.compiled_model = compiled_model
        self.infer_request = compiled_model.create_infer_request()
        self.input_dtypes = {
            inp.any_name: _ov_element_to_np_dtype(inp.element_type)
            for inp in compiled_model.inputs
        }
        self.output_ports = {out.any_name: out for out in compiled_model.outputs}
        self.calls = 0

    def __call__(self, inputs):
        import numpy as np
        feed = {}
        for name, dtype in self.input_dtypes.items():
            arr = np.asarray(inputs[name])
            if arr.dtype != dtype:
                arr = arr.astype(dtype, copy=False)
            feed[name] = np.ascontiguousarray(arr)
        raw = self.infer_request.infer(feed)
        self.calls += 1
        return {name: np.array(raw[port], copy=True) for name, port in self.output_ports.items()}


POLYPHASE_IR = "polyphase-ir"
IR_MODELS = ("encoder.xml", "encoder.bin", "flow_decoder.xml", "flow_decoder.bin")


def verify_native_manifest(directory, config):
    """Validate native model files and the auxiliary weights before use or conversion."""
    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise OvCacheCompatibilityError(f"Missing or unreadable OpenVINO SoVITS manifest: {exc}") from exc

    if not manifest.get("validated"):
        raise OvCacheCompatibilityError("OpenVINO SoVITS manifest is not validated; rebuild with prepare-ov-sovits")
    recorded_id = manifest.get("identity", {})
    if recorded_id.get("graphVersion") != GRAPH_VERSION:
        raise OvCacheCompatibilityError(
            f"Incompatible OpenVINO SoVITS graphVersion {recorded_id.get('graphVersion')!r}; expected {GRAPH_VERSION!r}"
        )
    # Verify full identity when source + sovits weights are provided; allow lean configs without them.
    if config.get("source") and (config.get("models") or {}).get("sovits"):
        src_mod = Path(config["source"]) / "GPT_SoVITS" / "module"
        if src_mod.is_dir() and Path(config["models"]["sovits"]).is_file():
            expected_id = identity(config, graph_version=GRAPH_VERSION)
            if recorded_id != expected_id:
                raise OvCacheCompatibilityError("OpenVINO SoVITS manifest identity mismatch; rebuild locally")

    models_map = manifest.get("models")
    if not isinstance(models_map, dict):
        raise OvCacheCompatibilityError("OpenVINO SoVITS manifest missing 'models' checksum map")
    required = IR_MODELS if manifest.get("sourceMode") == POLYPHASE_IR else REQUIRED_MODELS
    for req_name in required:
        if req_name not in models_map:
            raise OvCacheCompatibilityError("Missing required model in manifest: " + req_name)
        model_path = directory / req_name
        if not model_path.is_file():
            raise OvCacheCompatibilityError("Missing required model file: " + req_name)
        if sha256(model_path) != models_map[req_name]:
            raise OvCacheCompatibilityError(f"OpenVINO SoVITS checksum mismatch for {req_name}")

    aux_name = manifest.get("auxFile") or AUX_FILENAME
    aux_path = directory / aux_name
    if not aux_path.is_file():
        raise OvCacheCompatibilityError(f"Missing {aux_name} in {directory}; re-run prepare-ov-sovits")
    recorded_aux_sha = manifest.get("auxSha256")
    if not recorded_aux_sha or sha256(aux_path) != recorded_aux_sha:
        raise OvCacheCompatibilityError(f"Checksum mismatch for {aux_name}; re-run prepare-ov-sovits")

    return manifest


class OvSovitsNative:
    """Zero-PyTorch OpenVINO + pure-NumPy SoVITS streaming acoustic engine."""

    def __init__(self, directory, config, ov_core=None):
        import numpy as np
        directory = Path(directory)
        manifest = verify_native_manifest(directory, config)
        recorded_id = manifest["identity"]
        aux_path = directory / (manifest.get("auxFile") or AUX_FILENAME)
        with np.load(aux_path, allow_pickle=False) as aux:
            self.vq_embed = np.ascontiguousarray(aux["vq_embed"], dtype=np.float32)  # [1024, 768]
            self.enc_proj_w = np.ascontiguousarray(aux["enc_proj_w"], dtype=np.float32)  # [384, 192]
            self.enc_proj_b = np.ascontiguousarray(aux["enc_proj_b"], dtype=np.float32)  # [384]
            self.enc_out_channels = int(aux["enc_out_channels"].item())
            self.sampling_rate = int(aux["sampling_rate"].item())
            self.hop_length = int(aux["hop_length"].item())
            self.upsample_rates = [int(x) for x in aux["upsample_rates"].tolist()]
            self.semantic_frame_rate_hz = int(aux["semantic_frame_rate_hz"].item()) if "semantic_frame_rate_hz" in aux else 25
            self.mute_emb_sim_matrix = (
                np.ascontiguousarray(aux["mute_emb_sim_matrix"], dtype=np.float32)
                if "mute_emb_sim_matrix" in aux
                else None
            )

        upsample_prod = 1
        for r in self.upsample_rates:
            upsample_prod *= r
        self.upsample_rate = upsample_prod * (2 if self.semantic_frame_rate_hz == 25 else 1)

        precision = str(config.get("ovSovitsPrecision") or "f32").strip().lower()
        if precision not in VALID_PRECISIONS:
            raise ValueError(f"Unsupported ovSovitsPrecision: {precision!r}; expected one of {VALID_PRECISIONS}")
        ov_dev_pref = str(config.get("ovSovitsDevice") or "cpu").strip().lower()
        if ov_dev_pref not in VALID_DEVICES:
            raise ValueError(f"Unsupported ovSovitsDevice: {ov_dev_pref!r}; expected one of {VALID_DEVICES}")

        if ov_core is None:
            import openvino as ov
            ov_core = ov.Core()
            cache_dir = config.get("ovCacheDirectory")
            if not cache_dir and config.get("stateDir"):
                cache_dir = str(Path(config["stateDir"]) / "cache" / "openvino")
            if cache_dir:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                ov_core.set_property({"CACHE_DIR": str(cache_dir)})

        ov_device = resolve_ov_device(ov_core, ov_dev_pref, config_device=config.get("device", "igpu"))
        compile_cfg = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": precision,
        }
        ov_threads = resolve_ov_threads(config)
        if ov_device == "CPU":
            compile_cfg["INFERENCE_NUM_THREADS"] = str(ov_threads)
            # Bound the CPU JIT cache as new audio lengths arrive. Leave room for
            # commonly repeated block and tail lengths in a warm streaming session.
            compile_cfg["CPU_RUNTIME_CACHE_CAPACITY"] = 256

        try:
            full_name = str(ov_core.get_property(ov_device, "FULL_DEVICE_NAME")).strip()
        except Exception:
            full_name = ov_device

        is_ir = manifest.get("sourceMode") == POLYPHASE_IR
        extension = "xml" if is_ir else "onnx"
        enc_compiled = ov_core.compile_model(str(directory / f"encoder.{extension}"), ov_device, compile_cfg)
        fd_compiled = ov_core.compile_model(str(directory / f"flow_decoder.{extension}"), ov_device, compile_cfg)

        self.core = ov_core
        self.ov_device = ov_device
        self.ov_device_pref = ov_dev_pref
        self.ov_threads = ov_threads
        self.device_name = full_name
        self.precision = precision
        self.compile_config = dict(compile_cfg)
        self.flow_decoder_max_frames = int(recorded_id.get("flowDecoderMaxFrames", FLOW_DECODER_MAX_FRAMES))
        self.runners = {
            "encoder": _OvNumpyRunner(enc_compiled),
            "flow_decoder": _OvNumpyRunner(fd_compiled),
        }
        self.calls = 0
        self.encoder_calls = 0
        self.flow_decoder_calls = 0
        self.fallback_calls = 0
        self._window_cache = {}

    def _quantizer_decode(self, codes_np):
        import numpy as np
        idx = np.asarray(codes_np, dtype=np.int64).reshape(-1)
        # [T, 768] -> [1, 768, T]
        quantized = self.vq_embed[idx].T[None, :, :]
        if self.semantic_frame_rate_hz == 25:
            quantized = np.repeat(quantized, 2, axis=2)
        return np.ascontiguousarray(quantized, dtype=np.float32)

    def decode_streaming(
        self,
        codes_np,
        phones_np,
        ge_np,
        ge512_np,
        *,
        noise_scale=0.5,
        result_length=None,
        overlap_frames=None,
        rng=None,
    ):
        """Pure-NumPy streaming SoVITS decode: VQ -> OV encoder -> overlap -> proj -> noise -> OV flow_decoder."""
        import numpy as np
        y = self._quantizer_decode(codes_np)
        text = np.asarray(phones_np, dtype=np.int64).reshape(1, -1)
        ge512 = np.asarray(ge512_np, dtype=np.float32)
        ge = np.asarray(ge_np, dtype=np.float32)

        enc_out = self.runners["encoder"](dict(y=y, text=text, ge=ge512))
        self.calls += 1
        self.encoder_calls += 1
        x = np.asarray(enc_out["encoded"], dtype=np.float32)
        mask = np.asarray(enc_out["mask"], dtype=np.float32)

        if result_length is not None:
            frame_len = int(result_length) * (2 if self.semantic_frame_rate_hz == 25 else 1)
            x = x[:, :, -frame_len:].copy()
            mask = mask[:, :, -frame_len:].copy()

        if overlap_frames is not None:
            ov_arr = np.asarray(overlap_frames, dtype=np.float32)
            n = int(ov_arr.shape[-1])
            win_pair = self._window_cache.get(n)
            if win_pair is None:
                window = np.sin(np.arange(n * 2, dtype=np.float32) * (np.pi / float(n * 2))).astype(np.float32)
                win_pair = (window[:n].reshape(1, 1, -1), window[n:].reshape(1, 1, -1))
                self._window_cache[n] = win_pair
            x[:, :, :n] = win_pair[0] * x[:, :, :n] + win_pair[1] * ov_arr

        # 1x1 conv: enc.proj(x) * mask
        # x: [1, 192, F], enc_proj_w: [384, 192], enc_proj_b: [384]
        x2d = x[0]  # [192, F]
        stats = ((self.enc_proj_w @ x2d) + self.enc_proj_b[:, None])[None, :, :] * mask
        c = self.enc_out_channels
        m_p = stats[:, :c, :]
        logs_p = stats[:, c:, :]

        gen = rng if rng is not None else np.random.default_rng()
        noise = gen.standard_normal(m_p.shape, dtype=np.float32)
        z_p = m_p + noise * np.exp(logs_p) * float(noise_scale)

        fd_out = self.runners["flow_decoder"](dict(latent=z_p, mask=mask, ge=ge))["audio"]
        self.calls += 1
        self.flow_decoder_calls += 1
        audio_1d = np.asarray(fd_out, dtype=np.float32)[0, 0, :]
        return audio_1d, x, mask

    def sola_merge(self, prev_audio, next_audio, overlap_size, search_len=320):
        return sola_merge_np(prev_audio, next_audio, overlap_size, search_len=search_len)

    def audio_to_pcm16(self, audio_f32):
        return audio_to_pcm16_np(audio_f32)

    def close(self):
        self.runners.clear()
        self._window_cache.clear()
        self.core = None


def _export_sovits_aux(model, hps, config, aux_path):
    """Export pure-NumPy auxiliary weights needed by OvSovitsNative (zero PyTorch at runtime)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    vq_layer = model.quantizer.vq.layers[0]
    embed = vq_layer._codebook.embed.detach().cpu().float()
    if hasattr(vq_layer, "project_out") and isinstance(vq_layer.project_out, torch.nn.Linear):
        embed = vq_layer.project_out(embed).detach().cpu().float()
    vq_embed = np.ascontiguousarray(embed.numpy(), dtype=np.float32)

    enc_proj_w = np.ascontiguousarray(model.enc_p.proj.weight.detach().cpu().float().squeeze(-1).numpy(), dtype=np.float32)
    enc_proj_b = np.ascontiguousarray(model.enc_p.proj.bias.detach().cpu().float().numpy(), dtype=np.float32)

    payload = dict(
        vq_embed=vq_embed,
        enc_proj_w=enc_proj_w,
        enc_proj_b=enc_proj_b,
        enc_out_channels=np.int64(model.enc_p.out_channels),
        sampling_rate=np.int64(hps["data"]["sampling_rate"]),
        hop_length=np.int64(hps["data"]["hop_length"]),
        upsample_rates=np.asarray(hps["model"]["upsample_rates"], dtype=np.int64),
        semantic_frame_rate_hz=np.int64(25 if getattr(model, "semantic_frame_rate", "25hz") == "25hz" else 50),
        overlap_length=np.int64(2),
        min_chunk_length=np.int64(16),
    )

    gpt_path = (config.get("models") or {}).get("gpt")
    if gpt_path and Path(gpt_path).is_file():
        ckpt = torch.load(gpt_path, map_location="cpu", weights_only=False)
        weight = ckpt.get("weight", {})
        cb_key = "model.ar_audio_embedding.word_embeddings.weight"
        if cb_key not in weight:
            cb_key = "ar_audio_embedding.word_embeddings.weight"
        if cb_key in weight:
            cb = weight[cb_key].detach().cpu().float()
            mute_idx = 486
            if cb.shape[0] > mute_idx:
                sim = F.cosine_similarity(cb[mute_idx].unsqueeze(0), cb, dim=-1).numpy()
                payload["mute_emb_sim_matrix"] = np.ascontiguousarray(sim, dtype=np.float32)

    np.savez(aux_path, **payload)
    return aux_path


def _rel_rmse(actual, expected):
    import torch
    a = actual.detach().float().cpu()
    b = expected.detach().float().cpu()
    denom = b.square().mean().sqrt().clamp_min(1e-6)
    rmse = (a - b).square().mean().sqrt() / denom
    max_abs = (a - b).abs().max()
    finite = bool(torch.isfinite(a).all())
    return dict(relativeRmse=float(rmse.item()), maxAbs=float(max_abs.item()), finite=finite)


def prepare(config, directory, capture=None, from_onnx=None, precision=None):
    """CPU-only preparation of OpenVINO SoVITS ONNX models and validated manifest.json."""
    import onnx
    import openvino as ov
    import torch
    from process_ckpt import load_sovits_new, get_sovits_version_from_path_fast
    from module.models import SynthesizerTrn

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)

    val_precision = str(precision or config.get("ovSovitsPrecision") or "f32").strip().lower()
    if val_precision not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported ovSovitsPrecision: {val_precision!r}")

    data = load_sovits_new(config["models"]["sovits"])
    hps = data["config"]
    kwargs = dict(hps["model"])
    version = get_sovits_version_from_path_fast(config["models"]["sovits"])[1]
    kwargs.update(semantic_frame_rate="25hz", version=version)
    model = SynthesizerTrn(
        hps["data"]["filter_length"] // 2 + 1,
        hps["train"]["segment_size"] // hps["data"]["hop_length"],
        n_speakers=hps["data"]["n_speakers"],
        **kwargs,
    )
    model.load_state_dict(data["weight"], strict=False)
    model = model.eval().to("cpu").float()
    for p in model.parameters():
        p.requires_grad_(False)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model.enc_p

        def forward(self, y, text, ge):
            yl = torch.ones(1, device=y.device, dtype=torch.int64) * y.shape[2]
            tl = torch.ones(1, device=y.device, dtype=torch.int64) * text.shape[1]
            result = self.model(y, yl, text, tl, ge)
            return result[-2], result[-1]

    class FlowDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.flow = model.flow
            self.dec = model.dec

        def forward(self, latent, mask, ge):
            z = self.flow(latent, mask, g=ge, reverse=True)
            return self.dec(z * mask, g=ge)

    if capture:
        real = torch.load(capture, map_location="cpu", weights_only=False)
        ea = real["encoder"]["args"]
        fa = real["flow"]["args"]
        fk = real["flow"]["kwargs"]
        enc_y = ea[0].detach().cpu().float()
        enc_text = ea[2].detach().cpu().long()
        enc_ge = ea[4].detach().cpu().float()
        f_latent = fa[0].detach().cpu().float()
        f_mask = fa[1].detach().cpu().float()
        f_ge = fk["g"].detach().cpu().float()
        if f_latent.shape[2] > FLOW_DECODER_MAX_FRAMES:
            f_latent = f_latent[:, :, :FLOW_DECODER_MAX_FRAMES].contiguous()
            f_mask = f_mask[:, :, :FLOW_DECODER_MAX_FRAMES].contiguous()
    else:
        gen = torch.Generator(device="cpu").manual_seed(9001)
        frames = 48
        phones = 24
        inter_channels = int(kwargs.get("inter_channels", 192))
        gin_channels = int(kwargs.get("gin_channels", 1024 if getattr(model, "is_v2pro", False) else 512))
        enc_ge_dim = 512 if getattr(model, "is_v2pro", False) else gin_channels
        vocab_size = int(model.enc_p.text_embedding.num_embeddings)
        enc_y = torch.randn((1, 768, frames), generator=gen, dtype=torch.float32) * 0.5
        enc_text = torch.randint(1, min(vocab_size, 200), (1, phones), generator=gen, dtype=torch.int64)
        enc_ge = torch.randn((1, enc_ge_dim, 1), generator=gen, dtype=torch.float32) * 0.5
        f_latent = torch.randn((1, inter_channels, frames), generator=gen, dtype=torch.float32) * 0.5
        f_mask = torch.ones((1, 1, frames), dtype=torch.float32)
        f_ge = torch.randn((1, gin_channels, 1), generator=gen, dtype=torch.float32) * 0.5

    cases = [
        ("encoder", Encoder(), (enc_y, enc_text, enc_ge), ["y", "text", "ge"], ["encoded", "mask"]),
        ("flow_decoder", FlowDecoder(), (f_latent, f_mask, f_ge), ["latent", "mask", "ge"], ["audio"]),
    ]

    source_mode = "from-onnx" if from_onnx else "cpu-export"
    report = dict(
        identity=identity(config, graph_version=GRAPH_VERSION, flow_decoder_max_frames=FLOW_DECODER_MAX_FRAMES),
        validated=False,
        sourceMode=source_mode,
        validationPrecision=val_precision,
        openvino=ov.__version__,
        models={},
        modules={},
        coverage=(
            "SoVITS acoustic encoder core and fused reverse flow + waveform decoder via OpenVINO; "
            "streaming overlap, projection, noise and reference encoders remain Torch"
        ),
    )
    (directory / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    core = ov.Core()
    compile_cfg = {
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_NUM_THREADS": str(resolve_ov_threads(config)),
        "INFERENCE_PRECISION_HINT": val_precision,
    }
    rmse_limit = 0.035 if val_precision == "bf16" else (0.01 if from_onnx else 0.005)

    for name, wrapped, args, input_names, output_names in cases:
        onnx_path = directory / f"{name}.onnx"
        t0 = time.perf_counter()
        if from_onnx:
            src_onnx = Path(from_onnx) / f"{name}.onnx"
            if not src_onnx.is_file():
                raise FileNotFoundError(f"Missing source ONNX file for --from-onnx: {src_onnx}")
            shutil.copyfile(src_onnx, onnx_path)
            onnx.checker.check_model(str(onnx_path))
        else:
            axes = {n: {2: "frames"} for n in input_names + output_names if n not in ("text", "ge")}
            if name == "encoder":
                axes["text"] = {1: "phones"}
            if name == "flow_decoder":
                axes["audio"] = {2: "samples"}
            with open(onnx_path, "xb") as file:
                torch.onnx.export(
                    wrapped,
                    args,
                    file,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=axes,
                    opset_version=17,
                    dynamo=False,
                )
            onnx.checker.check_model(str(onnx_path))
        export_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        ov_model = core.read_model(str(onnx_path))
        compiled = core.compile_model(ov_model, "CPU", compile_cfg)
        compile_ms = (time.perf_counter() - t1) * 1000
        runner = _OvCompiledRunner(compiled)

        with torch.inference_mode():
            expected = wrapped(*args)
            expected = expected if isinstance(expected, tuple) else (expected,)
            actual = runner(dict(zip(input_names, args)))
            checks = {}
            for key, ref in zip(output_names, expected):
                metrics = _rel_rmse(actual[key], ref)
                checks[key] = metrics
                if not metrics["finite"] or metrics["relativeRmse"] > rmse_limit:
                    raise RuntimeError(
                        f"OpenVINO SoVITS numeric validation failed for {name}.{key} "
                        f"(precision={val_precision}, limit={rmse_limit}): {metrics}"
                    )

        digest = sha256(onnx_path)
        report["models"][onnx_path.name] = digest
        report["modules"][name] = dict(
            exportMs=export_ms,
            compileMs=compile_ms,
            checks=checks,
            onnxSha256=digest,
        )
        (directory / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    aux_path = directory / AUX_FILENAME
    _export_sovits_aux(model, hps, config, aux_path)
    report["auxFile"] = AUX_FILENAME
    report["auxSha256"] = sha256(aux_path)
    report["validated"] = True
    (directory / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report
