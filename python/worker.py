"""SovitsKit MIT bridge. Upstream runtime and weights retain their own licenses.
Private process protocol: config line, ready, request lines, PCM16 events, done.
"""
import base64
import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback
import queue
import threading

from startup_profile import mark, hook, install_components
from native_paths import add_dll_directories
mark("worker.enter")
protocol = sys.stdout
class RequestCancelled(BaseException):
    """Cooperative cancellation bypasses upstream's model-reloading error handler."""

class ReferenceResourceFailure(BaseException):
    """Do not let upstream reload models after a reference-cache resource failure."""


def _module_is_on_device(module, device):
    if module is None:
        return False
    target = str(device)
    for p in module.parameters():
        if str(p.device) == target or p.device.type == target:
            return True
    for b in module.buffers():
        if str(b.device) == target or b.device.type == target:
            return True
    return False


def _ensure_module_device(module, device, dtype=None):
    if module is None:
        return False
    need_move = False
    for p in module.parameters():
        if p.device != device or (dtype is not None and p.is_floating_point() and p.dtype != dtype):
            need_move = True
            break
    if not need_move:
        for b in module.buffers():
            if b.device != device or (dtype is not None and b.is_floating_point() and b.dtype != dtype):
                need_move = True
                break
    if need_move:
        if dtype is not None:
            module.to(device=device, dtype=dtype)
        else:
            module.to(device)
        return True
    return False


def _process_rss_mib():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _clear_module_weights(module):
    if module is None:
        return
    for sub in module.modules():
        for name in list(sub._parameters.keys()):
            sub._parameters[name] = None
        for name in list(sub._buffers.keys()):
            sub._buffers[name] = None


def resolve_torch_device(config):
    return "cpu" if config["device"] == "igpu" else config["device"]


def resolve_g2pw_device(config, env=None):
    if config["device"] in ("cpu", "igpu"):
        return "cpu"
    explicit = config.get("g2pwDevice")
    if explicit in ("cpu", "cuda"):
        return explicit
    env_map = os.environ if env is None else env
    raw = str(env_map.get("SOVITSKIT_G2PW_DEVICE", "cpu")).strip().lower()
    return "cuda" if raw == "cuda" else "cpu"


def resolve_ready_device_telemetry(config, tts_configs, tts_cfg_dict, effective_g2pw_device):
    effective_bert_device = "cpu" if str(getattr(tts_configs, "bert_device", tts_cfg_dict["bert_device"])) == "cpu" else "cuda"
    effective_bert_cpu_dtype = str(getattr(tts_configs, "bert_cpu_dtype", tts_cfg_dict["bert_cpu_dtype"])) if effective_bert_device == "cpu" else None
    return dict(
        bertDevice=effective_bert_device,
        bertCpuDtype=effective_bert_cpu_dtype,
        g2pwDevice=effective_g2pw_device,
        onnxCpuOnly=effective_g2pw_device == "cpu",
    )


def build_tts_config_dict(config, env=None):
    env_map = os.environ if env is None else env
    is_cuda = config["device"] == "cuda"
    torch_device = resolve_torch_device(config)
    accel = config.get("acceleration", "none")
    check_gpt = bool(env_map.get("SOVITSKIT_CHECK_GPT"))
    capture_sovits = bool(env_map.get("SOVITSKIT_CAPTURE_SOVITS"))
    bert_device = "cpu" if config["device"] in ("cpu", "igpu") else (config.get("bertDevice") or config["device"])
    bert_cpu_dtype = config.get("bertCpuDtype") or "bf16"
    return dict(
        device=torch_device,
        is_half=is_cuda,
        version="v2ProPlus",
        t2s_weights_path=config["models"]["gpt"],
        vits_weights_path=config["models"]["sovits"],
        bert_base_path=config["models"]["bert"],
        cnhuhbert_base_path=config["models"]["hubert"],
        defer_t2s_transformer_to_cpu=is_cuda and accel in ("trt-gpt", "trt-gpt-sovits") and not check_gpt,
        defer_vits_trt_parts_to_cpu=is_cuda and accel == "trt-gpt-sovits" and not capture_sovits,
        defer_reference_models_to_cpu=is_cuda and accel != "trt-speaker",
        bert_device=bert_device,
        bert_cpu_dtype=bert_cpu_dtype,
    )


def release_replaced_t2s_weights(tts, ggml_gpt, skip_fallback=False):
    """Release redundant PyTorch T2S transformer layers when GgmlTransformer is active."""
    import torch
    released = []
    if ggml_gpt is None:
        return released
    t2s_inner = getattr(getattr(tts, "t2s_model", None), "model", None)
    if t2s_inner is not None:
        h = getattr(t2s_inner, "h", None)
        if isinstance(h, torch.nn.Module):
            _clear_module_weights(h)
            t2s_inner.h = None
            released.append("t2s.h")
    if not skip_fallback:
        fb = getattr(ggml_gpt, "fallback", None)
        if fb is not None:
            if isinstance(fb, torch.nn.Module):
                _clear_module_weights(fb)
            elif hasattr(fb, "blocks"):
                for block in getattr(fb, "blocks", ()):
                    if isinstance(block, torch.nn.Module):
                        _clear_module_weights(block)
            ggml_gpt.fallback = None
            released.append("t2s.fallback")
    if released:
        gc.collect()
    return released


class _LazySVProxy:
    """Placeholder SV wrapper when ERes2Net loading is skipped or unloaded for RSS slimming."""

    def __init__(self, loader_fn, prompt_cache_fn):
        self._loader_fn = loader_fn
        self._prompt_cache_fn = prompt_cache_fn
        self._real = None
        self.embedding_model = None
        self.is_half = False

    def ensure_loaded(self):
        if self._real is None or getattr(self._real, "embedding_model", None) is None:
            self._real = self._loader_fn()
            self.embedding_model = getattr(self._real, "embedding_model", None)
            self.is_half = bool(getattr(self._real, "is_half", False))
        return self._real

    def compute_embedding3(self, wav, *args, **kwargs):
        cache = self._prompt_cache_fn()
        cached_sv = cache.get("sv_emb") if isinstance(cache, dict) else None
        if cached_sv is not None:
            if isinstance(cached_sv, (list, tuple)) and len(cached_sv) > 0:
                return cached_sv[0]
            return cached_sv
        real = self.ensure_loaded()
        return real.compute_embedding3(wav, *args, **kwargs)

    def unload(self):
        if self._real is not None:
            emb = getattr(self._real, "embedding_model", None)
            if emb is not None:
                _clear_module_weights(emb)
                self._real.embedding_model = None
            self._real = None
        self.embedding_model = None
        gc.collect()


class ReferenceRssLifecycle:
    """Manages skip-load and post-warmup unloading of HuBERT and ERes2Net on CPU/iGPU."""

    def __init__(self, config, probe_result=None):
        self.config = config
        self.probe = probe_result or dict(valid=False, hasSvEmb=False, reason=None)
        self.skipped_hubert = False
        self.skipped_sv = False
        self.unloaded_hubert = False
        self.unloaded_sv = False
        self._orig_init_hubert = None
        self._orig_init_sv = None
        self._tts = None
        self._sv_proxy = None

    def install_init_hooks(self, tts_cls):
        self._orig_init_hubert = tts_cls.init_cnhuhbert_weights
        self._orig_init_sv = tts_cls.init_sv_model
        if not self.probe.get("valid"):
            return
        ctrl = self

        def skipped_init_hubert(tts_self, base_path):
            tts_self.cnhuhbert_model = None
            ctrl.skipped_hubert = True

        tts_cls.init_cnhuhbert_weights = skipped_init_hubert

        if self.probe.get("hasSvEmb"):
            def skipped_init_sv(tts_self):
                def _load_real_sv():
                    tts_self.sv_model = None
                    ctrl._orig_init_sv(tts_self)
                    return tts_self.sv_model

                proxy = _LazySVProxy(_load_real_sv, lambda: getattr(tts_self, "prompt_cache", {}))
                ctrl._sv_proxy = proxy
                tts_self.sv_model = proxy
                ctrl.skipped_sv = True

            tts_cls.init_sv_model = skipped_init_sv

    def restore_init_hooks(self, tts_cls):
        if self._orig_init_hubert is not None:
            tts_cls.init_cnhuhbert_weights = self._orig_init_hubert
        if self._orig_init_sv is not None:
            tts_cls.init_sv_model = self._orig_init_sv

    def attach(self, tts):
        self._tts = tts
        orig_set_prompt_semantic = tts._set_prompt_semantic
        ctrl = self

        def lazy_set_prompt_semantic(ref_wav_path):
            if tts.cnhuhbert_model is None and ctrl._orig_init_hubert is not None:
                ctrl._orig_init_hubert(tts, tts.configs.cnhuhbert_base_path)
                ctrl.unloaded_hubert = False
            return orig_set_prompt_semantic(ref_wav_path)

        tts._set_prompt_semantic = lazy_set_prompt_semantic

        # Ensure sv_model supports unload + transparent reload even when loaded at startup.
        if getattr(tts, "sv_model", None) is not None and not isinstance(tts.sv_model, _LazySVProxy):
            real_sv = tts.sv_model

            def _reload_sv():
                tts.sv_model = None
                ctrl._orig_init_sv(tts)
                return tts.sv_model

            orig_compute = real_sv.compute_embedding3

            def resilient_compute(wav, *args, **kwargs):
                if getattr(real_sv, "embedding_model", None) is None:
                    reloaded = _reload_sv()
                    real_sv.embedding_model = getattr(reloaded, "embedding_model", None)
                    tts.sv_model = real_sv
                return orig_compute(wav, *args, **kwargs)

            real_sv.compute_embedding3 = resilient_compute

    def unload_after_request(self, speaker_cache_ready=False):
        import torch
        unloaded = []
        if self._tts is None:
            return unloaded
        if self._tts.prompt_cache.get("ref_audio_path") is not None:
            hubert = getattr(self._tts, "cnhuhbert_model", None)
            if isinstance(hubert, torch.nn.Module):
                _clear_module_weights(hubert)
                self._tts.cnhuhbert_model = None
                self.unloaded_hubert = True
                unloaded.append("cnhuhbert")
        sv_cached = speaker_cache_ready or (self._tts.prompt_cache.get("sv_emb") is not None)
        if sv_cached:
            sv = getattr(self._tts, "sv_model", None)
            if isinstance(sv, _LazySVProxy):
                if sv.embedding_model is not None:
                    sv.unload()
                    self.unloaded_sv = True
                    unloaded.append("sv.embedding_model")
            elif sv is not None:
                emb = getattr(sv, "embedding_model", None)
                if isinstance(emb, torch.nn.Module):
                    _clear_module_weights(emb)
                    sv.embedding_model = None
                    self.unloaded_sv = True
                    unloaded.append("sv.embedding_model")
        if unloaded:
            gc.collect()
        return unloaded

    def summary(self):
        return dict(
            probeValid=bool(self.probe.get("valid")),
            skippedHubert=self.skipped_hubert,
            skippedSv=self.skipped_sv,
            unloadedHubert=self.unloaded_hubert,
            unloadedSv=self.unloaded_sv,
        )


def restore_deferred_t2s_model(tts, device, is_half=True):
    t2s = getattr(tts, 't2s_model', None)
    if t2s is None:
        return False
    t2s.to(device)
    if is_half and str(device) != 'cpu':
        t2s.half()
    return True


def restore_deferred_vits_model(tts, device, is_half=True):
    vits = getattr(tts, 'vits_model', None)
    if vits is None:
        return False
    vits.to(device)
    if is_half and str(device) != 'cpu':
        vits.half()
    return True


class _LazyRestoreT2SFallback:
    """Restores offloaded PyTorch T2S transformer weights on demand before fallback execution."""
    def __init__(self, model, fallback):
        self._model = model
        self._fallback = fallback

    def _restore(self, x):
        import torch
        dev = x.device
        dtype = x.dtype if x.is_floating_point() else None
        h = getattr(self._model, 'h', None)
        if isinstance(h, torch.nn.Module):
            _ensure_module_device(h, dev, dtype=dtype)
        if isinstance(self._fallback, torch.nn.Module):
            _ensure_module_device(self._fallback, dev, dtype=dtype)
        elif hasattr(self._fallback, 'blocks'):
            for block in self._fallback.blocks:
                if isinstance(block, torch.nn.Module):
                    _ensure_module_device(block, dev, dtype=dtype)

    def process_prompt(self, x, *args, **kwargs):
        self._restore(x)
        return self._fallback.process_prompt(x, *args, **kwargs)

    def decode_next_token(self, x, *args, **kwargs):
        self._restore(x)
        return self._fallback.decode_next_token(x, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._fallback, name)


def offload_trt_replaced_weights(tts, trt_gpt, trt_voice, skip_gpt_fallback=False, skip_sovits=False):
    import torch
    moved = []
    if trt_gpt is not None and not skip_gpt_fallback:
        t2s_inner = getattr(getattr(tts, 't2s_model', None), 'model', None)
        if t2s_inner is not None:
            h = getattr(t2s_inner, 'h', None)
            if isinstance(h, torch.nn.Module):
                h.to('cpu')
                moved.append('t2s.h')
            fb = getattr(trt_gpt, 'fallback', None)
            if fb is not None:
                if isinstance(fb, torch.nn.Module):
                    fb.to('cpu')
                    moved.append('t2s.fallback')
                elif hasattr(fb, 'blocks'):
                    for block in fb.blocks:
                        if isinstance(block, torch.nn.Module):
                            block.to('cpu')
                if not isinstance(fb, _LazyRestoreT2SFallback):
                    trt_gpt.fallback = _LazyRestoreT2SFallback(t2s_inner, fb)
    if trt_voice is not None and not skip_sovits:
        vits = getattr(tts, 'vits_model', None)
        if vits is not None:
            enc_p = getattr(vits, 'enc_p', None)
            if isinstance(enc_p, torch.nn.Module):
                for name, child in enc_p.named_children():
                    if name != 'proj':
                        child.to('cpu')
                        moved.append('vits.enc_p.' + name)
            for attr in ('flow', 'dec'):
                part = getattr(vits, attr, None)
                if isinstance(part, torch.nn.Module):
                    part.to('cpu')
                    moved.append('vits.' + attr)
    return moved


def share_trt_device_memory(trt_gpt, trt_voice, engine_cls=None):
    engines = []
    if trt_gpt is not None:
        if hasattr(trt_gpt, 'all_engines'):
            engines.extend(trt_gpt.all_engines())
        else:
            for attr in ('prefill', 'step'):
                eng = getattr(trt_gpt, attr, None)
                if eng is not None:
                    engines.append(eng)
    if trt_voice is not None:
        if hasattr(trt_voice, 'all_engines'):
            engines.extend(trt_voice.all_engines())
        elif hasattr(trt_voice, 'engines'):
            engines.extend(trt_voice.engines.values())
    if not engines:
        return 0
    if engine_cls is None:
        import trt_ar
        engine_cls = getattr(trt_ar, 'Engine', None)
    if engine_cls is not None and hasattr(engine_cls, 'share_device_memory'):
        engine_cls.share_device_memory(engines)
        return len(engines)
    return 0


class ReferenceModelLifecycle:
    """Offloads one-time reference encoders to CPU after fixed-reference warmup and restores on change."""
    def __init__(self, tts, device, cache_speaker=True, empty_cache_fn=None):
        self.tts = tts
        self.device = str(device)
        self.cache_speaker = bool(cache_speaker)
        self._empty_cache_fn = empty_cache_fn
        self._offloaded = {}
        self.offloaded_ref_path = None

    def _offload_module(self, key, module):
        import torch
        if module is None or not isinstance(module, torch.nn.Module):
            return False
        if not _module_is_on_device(module, self.device):
            return False
        module.to('cpu')
        self._offloaded[key] = module
        return True

    def _flush_cache(self):
        if self._empty_cache_fn is not None:
            self._empty_cache_fn()
        elif self.device.startswith('cuda'):
            import torch
            torch.cuda.empty_cache()

    def offload_prompt_extractors(self):
        if self.device == 'cpu':
            return []
        moved = []
        if self._offload_module('cnhuhbert', getattr(self.tts, 'cnhuhbert_model', None)):
            moved.append('cnhuhbert')
        vits = getattr(self.tts, 'vits_model', None)
        if vits is not None and self._offload_module('vits.ssl_proj', getattr(vits, 'ssl_proj', None)):
            moved.append('vits.ssl_proj')
        if moved:
            self.offloaded_ref_path = self.tts.prompt_cache.get('ref_audio_path')
            self._flush_cache()
        return moved

    def offload_after_request(self, speaker_cache_ready=False, ge_cache_ready=False):
        if self.device == 'cpu':
            return []
        moved = []
        if self.tts.prompt_cache.get('ref_audio_path') is not None:
            if self._offload_module('cnhuhbert', getattr(self.tts, 'cnhuhbert_model', None)):
                moved.append('cnhuhbert')
            vits = getattr(self.tts, 'vits_model', None)
            if vits is not None and self._offload_module('vits.ssl_proj', getattr(vits, 'ssl_proj', None)):
                moved.append('vits.ssl_proj')
        if self.cache_speaker and speaker_cache_ready:
            sv = getattr(self.tts, 'sv_model', None)
            if sv is not None and self._offload_module('sv.embedding_model', getattr(sv, 'embedding_model', None)):
                moved.append('sv.embedding_model')
        if ge_cache_ready:
            vits = getattr(self.tts, 'vits_model', None)
            if vits is not None:
                for attr in ('ref_enc', 'sv_emb', 'ge_to512', 'prelu'):
                    if self._offload_module('vits.' + attr, getattr(vits, attr, None)):
                        moved.append('vits.' + attr)
        if moved:
            self.offloaded_ref_path = self.tts.prompt_cache.get('ref_audio_path')
            self._flush_cache()
        return moved

    def restore_speaker_model(self, target_device=None):
        module = self._offloaded.pop('sv.embedding_model', None)
        if module is not None:
            module.to(target_device or self.device)
            return True
        return False

    def restore_all(self, target_device=None):
        if not self._offloaded:
            return []
        dest = target_device or self.device
        restored = []
        for key, module in list(self._offloaded.items()):
            module.to(dest)
            restored.append(key)
        self._offloaded.clear()
        self.offloaded_ref_path = None
        return restored

    def before_request(self, ref_audio_path):
        if self._offloaded and ref_audio_path != self.offloaded_ref_path:
            return self.restore_all()
        return []

def guard_reference(call,status,oom_type):
    def guarded(*args,**kwargs):
        try: result=call(*args,**kwargs)
        except (oom_type,MemoryError) as error:
            raise ReferenceResourceFailure('Reference initialization failed; close this Session and free resources before retrying: '+str(error)) from error
        except RuntimeError as error:
            if any(token in str(error).lower() for token in ['cuda error','cuda out of memory','cudnn_status']):
                raise ReferenceResourceFailure('Reference GPU execution failed; Session must exit: '+str(error)) from error
            raise
        reason=(status().get('reason')or'').lower()
        if any(token in reason for token in ['cuda error','cuda out of memory','cudnn_status','cannot allocate memory',"can't allocate memory"]):
            raise ReferenceResourceFailure('Reference cache resource failure; Session must exit: '+reason)
        return result
    return guarded

def emit(event, **fields):
    protocol.write(json.dumps(dict(event=event, **fields), ensure_ascii=False) + "\n")
    protocol.flush()

def main():
    started = time.perf_counter()
    config = json.loads(sys.stdin.readline())
    if config["device"] in ("cpu", "igpu"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if config["device"] == "igpu" and "VK_LOADER_LAYERS_DISABLE" not in os.environ:
        os.environ["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
    if config.get("ggmlBinDirectory") and "SOVITSKIT_GGML_BIN_DIR" not in os.environ:
        os.environ["SOVITSKIT_GGML_BIN_DIR"] = str(config["ggmlBinDirectory"])
    marker=os.environ.get('SOVITSKIT_START_MARKER')
    if marker:
        with open(marker,'x',encoding='utf8') as f: json.dump(dict(pid=os.getpid(),parentPid=os.getppid(),executable=sys.executable),f)
    source = Path(config["source"])
    dll_handles = add_dll_directories()
    os.chdir(source)
    sys.path[:0] = [str(source), str(source / "GPT_SoVITS")]
    os.environ["version"] = "v2ProPlus"
    os.environ["bert_path"] = config["models"]["bert"]
    with contextlib.redirect_stdout(sys.stderr):
        mark("torch.import.start")
        import torch
        mark("torch.import.end")
        hook(torch,"load","torch.deserialize")
        if os.environ.get("SOVITSKIT_LIFECYCLE_TRACE"):
            import onnxruntime
            hook(onnxruntime.InferenceSession,"__init__","ort.session.initialize")
        torch.set_num_threads(config["threads"])
        effective_g2pw_device = resolve_g2pw_device(config)
        os.environ["SOVITSKIT_G2PW_DEVICE"] = effective_g2pw_device
        if effective_g2pw_device == "cpu":
            # Upstream G2PW otherwise selects CUDA from ORT availability independently of torch.device.
            # Restrict this child only, keeping CPU G2PW completely free of GPU work.
            import onnxruntime
            onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
        if config["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA explicitly requested but unavailable; refusing silent CPU fallback")
        mark("upstream.import.start")
        from TTS_infer_pack import TTS as upstream
        mark("upstream.import.end")
        from reference_audio import install_reference_audio
        install_reference_audio(upstream)
        TTS, TTS_Config = upstream.TTS, upstream.TTS_Config
        acceleration = {"setupMs": 0.0, "calls": 0, "used": "none", "fallback": None}
        create_original = upstream.create_acceleration
        def create_measured(*args, **kwargs):
            start = time.perf_counter()
            obj = create_original(*args, **kwargs)
            acceleration["setupMs"] += (time.perf_counter() - start) * 1000
            if obj is None:
                if config.get("acceleration") == "cuda-graph":
                    acceleration["fallback"] = "Upstream Graph backend unavailable; ordinary CUDA used"
                return None
            prepare_original = obj.prepare
            def prepare(*a, **kw):
                first = obj.engine is None
                t0 = time.perf_counter()
                ready = prepare_original(*a, **kw)
                if first: acceleration["setupMs"] += (time.perf_counter() - t0) * 1000
                if not ready: acceleration["fallback"] = "Upstream Graph prepare/capture failed; ordinary CUDA used (see stderr)"
                return ready
            obj.prepare = prepare
            infer_original = obj.infer_batch
            def infer(*a, **kw):
                result = infer_original(*a, **kw)
                acceleration["calls"] += 1
                acceleration["used"] = "cuda-graph" if obj.graph_enabled else "none"
                return result
            obj.infer_batch = infer
            return obj
        upstream.create_acceleration = create_measured
        tts_cfg_dict = build_tts_config_dict(config)
        cfg = TTS_Config({"custom": tts_cfg_dict})
        cfg.configs_path = str(Path(config["stateDir"]) / "runtime-infer.yaml")
        for name in ["init_t2s_weights","init_vits_weights","init_bert_weights","init_cnhuhbert_weights","init_sv_model","set_ref_audio","_set_prompt_semantic","_set_ref_spec"]: hook(TTS,name,"tts."+name)
        ref_rss_lifecycle = None
        use_rss_slimming = config["device"] == "igpu" or config.get("acceleration") in ("ggml-ov", "ov-cpu")
        if use_rss_slimming:
            probe_result = dict(valid=False, hasSvEmb=False, reason=None)
            if config.get("referenceFeaturesDirectory") and config.get("reference", {}).get("audio"):
                from reference_cache import probe_reference_cache
                probe_result = probe_reference_cache(
                    config["referenceFeaturesDirectory"],
                    config,
                    config["reference"]["audio"],
                )
            ref_rss_lifecycle = ReferenceRssLifecycle(config, probe_result=probe_result)
            ref_rss_lifecycle.install_init_hooks(TTS)
        mark("models.initialize.start")
        try:
            tts = TTS(cfg)
        finally:
            if ref_rss_lifecycle is not None:
                ref_rss_lifecycle.restore_init_hooks(TTS)
        mark("models.initialize.end")
        if ref_rss_lifecycle is not None:
            ref_rss_lifecycle.attach(tts)
        hook(tts.text_preprocessor,"segment_and_extract_feature_for_text","text.extract")
        install_components(tts,upstream)
        reference_features=None
        if config.get("referenceFeaturesDirectory"):
            from reference_cache import ReferenceFeatures,identity as reference_identity
            reference_features=ReferenceFeatures(tts,config["referenceFeaturesDirectory"],config["device"],lambda audio:reference_identity(config,audio))
            tts.set_ref_audio=guard_reference(tts.set_ref_audio,lambda:reference_features.stats,torch.cuda.OutOfMemoryError)
            hook(tts,"set_ref_audio","reference.features_cache")
        if config['device']=='cuda' and config.get('retainCudaCache',True):
            # This fixed-model Session owns its allocator until child shutdown.
            # Avoid upstream per-request gc.collect()/cuda.empty_cache().
            tts.empty_cache=lambda: None
        ref_lifecycle=ReferenceModelLifecycle(tts,config["device"],cache_speaker=bool(config.get("cacheSpeaker"))) if config["device"]=="cuda" else None
        if ref_lifecycle is not None:
            orig_set_ref=tts.set_ref_audio
            def managed_set_ref(audio_path):
                ref_lifecycle.restore_all()
                result=orig_set_ref(audio_path)
                ref_lifecycle.offload_prompt_extractors()
                return result
            tts.set_ref_audio=managed_set_ref
        trt_gpt=None
        gpt_error=None
        gpt_load_ms=0.0
        if config.get('acceleration') in ['trt-gpt','trt-gpt-sovits']:
            start=time.perf_counter()
            try:
                import trt_ar
                hook(trt_ar,"sha256","gpt.sha256")
                hook(trt_ar.Engine,"__init__","trt.engine.deserialize_context")
                from trt_ar import Transformer
                trt_gpt=Transformer(config['trtGptDirectory'],config,tts.t2s_model.model.t2s_transformer)
                tts.t2s_model.model.t2s_transformer=trt_gpt
            except (ImportError,RuntimeError,OSError,ValueError,KeyError) as exc:
                gpt_error=f'TRT GPT unavailable; PyTorch GPT used: {exc}'
                print(gpt_error,file=sys.stderr)
                if tts_cfg_dict.get("defer_t2s_transformer_to_cpu"):
                    restore_deferred_t2s_model(tts, config["device"], is_half=config["device"] == "cuda")
            gpt_load_ms=(time.perf_counter()-start)*1000
        trt_voice=None; voice_error=None; voice_load_ms=0.0
        if config.get('acceleration')=='trt-gpt-sovits':
            start=time.perf_counter()
            try:
                import trt_sovits
                hook(trt_sovits,"sha256","sovits.sha256")
                hook(trt_sovits.Engine,"__init__","trt.engine.deserialize_context")
                from trt_sovits import Modules
                trt_voice=Modules(config['trtSovitsDirectory'],config,tts.vits_model)
            except (ImportError,RuntimeError,OSError,ValueError,KeyError) as exc:
                voice_error=f'TRT SoVITS unavailable; PyTorch acoustic path used: {exc}'
                print(voice_error,file=sys.stderr)
                if tts_cfg_dict.get("defer_vits_trt_parts_to_cpu"):
                    restore_deferred_vits_model(tts, config["device"], is_half=config["device"] == "cuda")
            voice_load_ms=(time.perf_counter()-start)*1000
        trt_encoder=None
        trt_error=None
        trt_load_ms=0.0
        if config.get('acceleration')=='trt-speaker':
            start=time.perf_counter()
            try:
                from trt_speaker import TensorRtSpeaker
                trt_encoder=TensorRtSpeaker(config['trtSpeakerEngine'],config['source'],tts.sv_model.embedding_model)
                tts.sv_model.embedding_model=trt_encoder
            except (ImportError,RuntimeError,OSError,ValueError,KeyError) as exc:
                trt_error=f'TRT speaker unavailable; PyTorch speaker encoder used: {exc}'
                print(trt_error,file=sys.stderr)
            trt_load_ms=(time.perf_counter()-start)*1000
        ggml_gpt = None
        ggml_gpt_error = None
        ggml_gpt_load_ms = 0.0
        if config.get("acceleration") == "ggml-ov":
            start = time.perf_counter()
            try:
                from ggml_gpt import GgmlTransformer
                ggml_gpt = GgmlTransformer(config["ggmlGptDirectory"], config, tts.t2s_model.model.t2s_transformer)
                tts.t2s_model.model.t2s_transformer = ggml_gpt
            except (ImportError, RuntimeError, OSError, ValueError, KeyError) as exc:
                ggml_gpt_error = f"GGML GPT unavailable; PyTorch GPT used: {exc}"
                print(ggml_gpt_error, file=sys.stderr)
            ggml_gpt_load_ms = (time.perf_counter() - start) * 1000
        ov_voice = None
        ov_voice_error = None
        ov_sovits_load_ms = 0.0
        if config.get("acceleration") in ("ggml-ov", "ov-cpu"):
            start = time.perf_counter()
            try:
                import ov_sovits
                hook(ov_sovits, "sha256", "ov.sovits.sha256")
                from ov_sovits import OvSovitsModules
                ov_voice = OvSovitsModules(config["ovSovitsDirectory"], config, tts.vits_model)
            except (ImportError, RuntimeError, OSError, ValueError, KeyError) as exc:
                ov_voice_error = f"OpenVINO SoVITS unavailable; PyTorch acoustic path used: {exc}"
                print(ov_voice_error, file=sys.stderr)
            ov_sovits_load_ms = (time.perf_counter() - start) * 1000
        if ggml_gpt is not None and not os.environ.get("SOVITSKIT_CHECK_GPT"):
            release_replaced_t2s_weights(tts, ggml_gpt, skip_fallback=False)
        if (
            ov_voice is not None
            and not os.environ.get("SOVITSKIT_CAPTURE_SOVITS")
            and not os.environ.get("SOVITSKIT_KEEP_TORCH_WEIGHTS")
        ):
            ov_voice.release_replaced_torch_weights(tts.vits_model)
        if config["device"] == "cuda":
            share_trt_device_memory(trt_gpt, trt_voice)
            offload_trt_replaced_weights(
                tts,
                trt_gpt,
                trt_voice,
                skip_gpt_fallback=bool(os.environ.get('SOVITSKIT_CHECK_GPT')),
                skip_sovits=bool(os.environ.get('SOVITSKIT_CAPTURE_SOVITS')),
            )
            if trt_gpt is not None or trt_voice is not None:
                torch.cuda.empty_cache()
        expected_torch_device = resolve_torch_device(config)
        if str(tts.configs.device) != expected_torch_device:
            raise RuntimeError("Runtime device changed unexpectedly")
        counts = {"calls": 0, "ms": 0.0}
        speaker_cache={}
        cache_speaker_enabled = bool(config.get('cacheSpeaker', config['device'] == 'igpu'))
        original = tts.sv_model.compute_embedding3
        def measured(*args, **kwargs):
            wav=args[0]
            model_key = id(tts.sv_model) if ref_rss_lifecycle is not None else id(tts.sv_model.embedding_model)
            key=(model_key,id(wav),wav._version)
            if cache_speaker_enabled and speaker_cache.get('key')==key:
                counts['hits']+=1
                return speaker_cache['value']
            if ref_lifecycle is not None:
                ref_lifecycle.restore_speaker_model()
            t0 = time.perf_counter()
            if config["device"] == "cuda": torch.cuda.synchronize()
            value = original(*args, **kwargs)
            if cache_speaker_enabled:
                speaker_cache.update(key=(model_key,id(wav),wav._version),wav=wav,value=value)
            if config["device"] == "cuda": torch.cuda.synchronize()
            counts["calls"] += 1
            counts["ms"] += (time.perf_counter() - t0) * 1000
            return value
        tts.sv_model.compute_embedding3 = measured
        checked_gpt = trt_gpt or ggml_gpt
        if checked_gpt and os.environ.get('SOVITSKIT_CHECK_GPT') and getattr(checked_gpt, 'fallback', None) is not None:
            prefill_original=checked_gpt.process_prompt
            decode_original=checked_gpt.decode_next_token
            checked={}
            def compare(name,a,b):
                a=a.float(); b=b.float(); err=(a-b).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-6)
                print(f'GPTCHECK {name}: relativeRMSE={err.item()} maxAbs={(a-b).abs().max().item()}',file=sys.stderr,flush=True)
            def prefill_check(x,mask,padding=None,*args):
                expected=checked_gpt.fallback.process_prompt(x,mask,padding,*args)
                checked.update(k=expected[1],v=expected[2],steps=0)
                actual=prefill_original(x,mask,padding,*args)
                compare('prefill.hidden',expected[0],actual[0])
                if trt_gpt:
                    for i in [0,12,23]: compare(f'prefill.k.{i}',expected[1][i],actual[1][i][:,:x.shape[1]])
                return actual
            def decode_check(x,k,v,*args,**kw):
                actual=decode_original(x,k,v,*args,**kw)
                if checked['steps']<3:
                    expected=checked_gpt.fallback.decode_next_token(x,checked['k'],checked['v'],*args,**kw)
                    checked.update(k=expected[1],v=expected[2])
                    compare('step.hidden.'+str(checked['steps']),expected[0],actual[0])
                    checked['steps']+=1
                return actual
            checked_gpt.process_prompt=prefill_check
            checked_gpt.decode_next_token=decode_check
        if os.environ.get('SOVITSKIT_CAPTURE_SOVITS'):
            captured={}
            for label,part in [('encoder',tts.vits_model.enc_p),('flow',tts.vits_model.flow),('decoder',tts.vits_model.dec)]:
                def make_capture(label,fn):
                    def wrapped(*a,**kw):
                        if label not in captured:
                            def cpu(x): return x.detach().cpu() if torch.is_tensor(x) else x
                            captured[label]=dict(args=[cpu(x) for x in a],kwargs={k:cpu(v) for k,v in kw.items()})
                            if len(captured)==3: torch.save(captured,os.environ['SOVITSKIT_CAPTURE_SOVITS'])
                        return fn(*a,**kw)
                    return wrapped
                part.forward=make_capture(label,part.forward)
        profile={}
        trace_path=os.environ.get('SOVITSKIT_TRACE_GPU_PHASES')
        profiling=os.environ.get('SOVITSKIT_PROFILE')=='1' or bool(trace_path)
        if profiling:
            def trace_start(name):
                if not trace_path or config['device']!='cuda': return None
                events=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                events[0].record()
                start=time.time_ns()/1e6
                with open(trace_path,'a',encoding='utf8') as f: f.write(json.dumps(dict(event='start',phase=name,requestId=req['id'],timeMs=start,pid=os.getpid()))+'\n')
                return start,events
            def trace_end(name,state):
                if state is None:return
                start,events=state;events[1].record();events[1].synchronize()
                with open(trace_path,'a',encoding='utf8') as f: f.write(json.dumps(dict(event='end',phase=name,requestId=req['id'],timeMs=time.time_ns()/1e6,startMs=start,gpuElapsedMs=events[0].elapsed_time(events[1]),pid=os.getpid()))+'\n')
            capture=os.environ.get('SOVITSKIT_CAPTURE_AR')
            if capture:
                base_transformer=tts.t2s_model.model.t2s_transformer
                class CaptureTransformer:
                    captured=False
                    def process_prompt(self,*a,**kw): return base_transformer.process_prompt(*a,**kw)
                    def decode_next_token(self,x,k,v,*a,**kw):
                        if not self.captured:
                            torch.save(dict(x=x.detach().cpu(),k=[t.detach().cpu() for t in k],v=[t.detach().cpu() for t in v]),capture)
                            self.captured=True
                        return base_transformer.decode_next_token(x,k,v,*a,**kw)
                tts.t2s_model.model.t2s_transformer=CaptureTransformer()
            def timed(name,fn):
                def call(*a,**kw):
                    if config['device']=='cuda': torch.cuda.synchronize()
                    traced=trace_start(name)
                    start=time.perf_counter(); result=fn(*a,**kw)
                    if config['device']=='cuda': torch.cuda.synchronize()
                    profile[name]=profile.get(name,0.0)+(time.perf_counter()-start)*1000
                    trace_end(name,traced)
                    return result
                return call
            naive=tts.t2s_model.model.infer_panel_naive
            def timed_ar(*a,**kw):
                gen=naive(*a,**kw)
                while True:
                    if config['device']=='cuda': torch.cuda.synchronize()
                    traced=trace_start('gptArMs')
                    start=time.perf_counter()
                    try: value=next(gen)
                    except StopIteration: break
                    if config['device']=='cuda': torch.cuda.synchronize()
                    profile['gptArMs']=profile.get('gptArMs',0.0)+(time.perf_counter()-start)*1000
                    trace_end('gptArMs',traced)
                    yield value
            tts.t2s_model.model.infer_panel_naive=timed_ar
            tts.vits_model.decode_streaming=timed('sovitsStreamingMs',tts.vits_model.decode_streaming)
            if (trt_voice and getattr(trt_voice,'fused_flow_decoder',False)) or (ov_voice and getattr(ov_voice,'fused_flow_decoder',False)):
                tts.vits_model._flow_and_decode=timed('waveGeneratorMs',tts.vits_model._flow_and_decode)
            elif getattr(tts.vits_model, 'dec', None) is not None:
                tts.vits_model.dec.forward=timed('waveGeneratorMs',tts.vits_model.dec.forward)
    requests=queue.Queue(); controls={}; control_lock=threading.Lock(); active_cancel=None
    def read_requests():
        try:
            for line in sys.stdin:
                if not line.strip(): continue
                message=json.loads(line)
                if 'cancel' in message:
                    with control_lock: flag=controls.get(message['cancel'])
                    if flag is not None: flag.set()
                else:
                    request_id=message['id']
                    if type(request_id) is not int or request_id<1: raise ValueError('Invalid request id')
                    flag=threading.Event()
                    with control_lock: controls[request_id]=flag
                    requests.put((message,flag))
        except Exception as exc: requests.put(exc)
        finally: requests.put(None)
    def check_cancel():
        if active_cancel is not None and active_cancel.is_set(): raise RequestCancelled()
    tts.t2s_model.model._check_cancel=check_cancel
    base_transformer=tts.t2s_model.model.t2s_transformer
    class InterruptibleTransformer:
        def process_prompt(self,*a,**kw): check_cancel(); return base_transformer.process_prompt(*a,**kw)
        def decode_next_token(self,*a,**kw): check_cancel(); return base_transformer.decode_next_token(*a,**kw)
    tts.t2s_model.model.t2s_transformer=InterruptibleTransformer()
    threading.Thread(target=read_requests,daemon=True,name='sovitskit-control').start()
    inference_stream=torch.cuda.Stream() if config['device']=='cuda' else None
    if inference_stream: inference_stream.wait_stream(torch.cuda.current_stream())
    import importlib.metadata as metadata
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            if name == "onnxruntime":
                return metadata.version("onnxruntime-gpu")
            return "unknown"
    ready_devices = resolve_ready_device_telemetry(config, tts.configs, tts_cfg_dict, effective_g2pw_device)
    ggml_modules = ['gpt-transformer-prefill', 'gpt-transformer-step-24-layers'] if ggml_gpt else []
    ov_modules = ['sovits-acoustic-encoder-core', 'sovits-flow-decoder'] if ov_voice else []
    igpu_device = getattr(ggml_gpt, 'device_name', None) if ggml_gpt else None
    ov_sovits_device = ov_voice.ov_device_pref if ov_voice else (config.get('ovSovitsDevice') if config.get('acceleration') in ('ggml-ov', 'ov-cpu') else None)
    ov_sovits_device_name = ov_voice.device_name if ov_voice else None
    ov_sovits_precision = ov_voice.precision if ov_voice else (config.get('ovSovitsPrecision') if config.get('acceleration') in ('ggml-ov', 'ov-cpu') else None)
    package_names = ["torch", "torchaudio", "transformers", "onnxruntime", "numpy"]
    if ov_voice or config["device"] == "igpu" or config.get("acceleration") in ("ggml-ov", "ov-cpu"):
        package_names.append("openvino")
    mark("runtime.ready")
    emit(
        "ready",
        loadMs=(time.perf_counter() - started) * 1000,
        device=config["device"],
        **ready_devices,
        pid=os.getpid(),
        executable=sys.executable,
        prefix=sys.prefix,
        python=sys.version,
        packages={name: version(name) for name in package_names},
        accelerationRequested=config.get("acceleration", "none"),
        trtSpeakerLoadMs=trt_load_ms,
        trtGptLoadMs=gpt_load_ms,
        trtSovitsLoadMs=voice_load_ms,
        ggmlGptLoadMs=ggml_gpt_load_ms,
        ovSovitsLoadMs=ov_sovits_load_ms,
        igpuDevice=igpu_device,
        ovSovitsDevice=ov_sovits_device,
        ovSovitsDeviceName=ov_sovits_device_name,
        ovSovitsPrecision=ov_sovits_precision,
        ggmlModules=ggml_modules,
        ovModules=ov_modules,
        rssMiB=_process_rss_mib(),
        trtModules=(['speaker-encoder-forward3'] if trt_encoder else [])+(['gpt-transformer-prefill','gpt-transformer-step-24-layers'] if trt_gpt else [])+(['sovits-acoustic-encoder-core','sovits-flow-decoder'] if (trt_voice and getattr(trt_voice,'fused_flow_decoder',False)) else (['sovits-acoustic-encoder-core','sovits-reverse-flow','sovits-waveform-decoder'] if trt_voice else [])),
        torchModules=['kaldi-fbank','gpt-embedding-predict-sampling','sovits-overlap-projection-noise-reference','bert','hubert']+([] if (trt_gpt or ggml_gpt) else ['gpt-transformer'])+([] if (trt_voice or ov_voice) else ['sovits-encoder-flow-decoder']),
        flashAttention=False,
        gpu=torch.cuda.get_device_name() if config["device"] == "cuda" else None,
    )
    try:
        while True:
            item=requests.get()
            if item is None: break
            if isinstance(item,Exception): raise item
            req,active_cancel=item
            mark("request.start",requestId=req["id"])
            if reference_features: reference_features.begin_request()
            counts.update(calls=0, ms=0.0, hits=0)
            profile.clear()
            acceleration.update(setupMs=0.0, calls=0, used="none", fallback=None)
            if trt_encoder:
                trt_encoder.calls=0
                trt_encoder.fallback_calls=0
                trt_encoder.fallback_reason=None
            if trt_gpt:
                trt_gpt.prefill.calls=0; trt_gpt.step.calls=0; trt_gpt.fallback_calls=0
                trt_gpt.graph_replays=0; trt_gpt.graph_setup_ms=0.0
            if trt_voice: trt_voice.calls=0; trt_voice.fallback_calls=0
            if ggml_gpt:
                ggml_gpt.prefill_calls=0; ggml_gpt.step_calls=0; ggml_gpt.fallback_calls=0
            if ov_voice:
                ov_voice.calls=0; ov_voice.fallback_calls=0
            cuda = config["device"] == "cuda"
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            with contextlib.redirect_stdout(sys.stderr), (torch.cuda.stream(inference_stream) if inference_stream else contextlib.nullcontext()):
                if ref_lifecycle is not None:
                    ref_lifecycle.before_request(config["reference"]["audio"])
                inputs = dict(text=req["text"], text_lang=req.get("language", "zh"), ref_audio_path=config["reference"]["audio"], prompt_text=config["reference"]["text"], prompt_lang=config["reference"]["language"], seed=req["seed"], top_k=req["topK"], top_p=req["topP"], temperature=req["temperature"], batch_size=1, text_split_method="cut5", split_bucket=False, parallel_infer=True, streaming_mode=req.get("streaming", False), return_fragment=False, use_cuda_graph=config.get("acceleration") == "cuda-graph", use_flash_attention=False)
                gen=tts.run(inputs)
                was_cancelled=False
                try:
                    check_cancel()
                    for sr, pcm in gen:
                        check_cancel()
                        if pcm.dtype.kind != "i" or pcm.dtype.itemsize != 2 or pcm.ndim != 1:
                            raise RuntimeError("Expected upstream mono PCM16")
                        mark("request.pcm",requestId=req["id"],pcmBytes=pcm.nbytes)
                        emit("pcm", id=req['id'],sampleRate=int(sr), data=base64.b64encode(pcm.astype("<i2", copy=False).tobytes()).decode("ascii"))
                except RequestCancelled: was_cancelled=True
                finally:
                    gen.close()
                    with control_lock: controls.pop(req['id'],None)
                if was_cancelled:
                    if cuda: torch.cuda.synchronize()
                    emit('cancelled',id=req['id'])
                    continue
                if ref_lifecycle is not None:
                    ref_lifecycle.offload_after_request(
                        speaker_cache_ready=bool(speaker_cache),
                        ge_cache_ready=getattr(tts.vits_model, '_ge_cache', None) is not None,
                    )
                if ref_rss_lifecycle is not None:
                    ref_rss_lifecycle.unload_after_request(speaker_cache_ready=bool(speaker_cache))
            record_path = os.environ.get("SOVITSKIT_RECORD_IMPORTS")
            if record_path:
                site = Path(sys.prefix) / "Lib" / "site-packages"
                roots = set()
                for module in list(sys.modules.values()):
                    filename = getattr(module, "__file__", None)
                    if filename:
                        try: roots.add(Path(filename).resolve().relative_to(site.resolve()).parts[0])
                        except (ValueError, IndexError): pass
                import psutil
                native = [m.path for m in psutil.Process().memory_maps() if m.path.lower().startswith(str(Path(sys.prefix)).lower()) and m.path.lower().endswith((".dll", ".pyd"))]
                Path(record_path).write_text(json.dumps(dict(roots=sorted(roots), native=native), indent=2), encoding="utf-8")
            trt_calls=trt_encoder.calls if trt_encoder else 0
            trt_fallbacks=trt_encoder.fallback_calls if trt_encoder else 0
            used='trt-speaker' if trt_calls else acceleration['used']
            if counts['hits'] and not counts['calls']: used='speaker-cache'
            if trt_gpt and trt_gpt.step.calls: used='trt-gpt'
            if trt_gpt:
                profile.update(trtGptPrefillCalls=trt_gpt.prefill.calls,trtGptStepCalls=trt_gpt.step.calls,trtGptFallbackCalls=trt_gpt.fallback_calls)
                profile.update(trtGptGraphReplays=trt_gpt.graph_replays,trtGptGraphSetupMs=trt_gpt.graph_setup_ms)
                acceleration['setupMs']+=trt_gpt.graph_setup_ms
            if trt_voice:
                profile.update(trtSovitsCalls=trt_voice.calls,trtSovitsFallbackCalls=trt_voice.fallback_calls)
                if trt_voice.calls: used='trt-gpt-sovits' if trt_gpt and trt_gpt.step.calls else 'trt-sovits'
            if ggml_gpt:
                profile.update(
                    ggmlGptPrefillCalls=ggml_gpt.prefill_calls,
                    ggmlGptStepCalls=ggml_gpt.step_calls,
                    ggmlGptFallbackCalls=ggml_gpt.fallback_calls,
                )
                if ggml_gpt.step_calls:
                    used = 'ggml-gpt'
            if ov_voice:
                profile.update(
                    ovSovitsCalls=ov_voice.calls,
                    ovSovitsFallbackCalls=ov_voice.fallback_calls,
                )
                if ov_voice.calls:
                    used = 'ggml-ov' if (ggml_gpt and ggml_gpt.step_calls) else 'ov-cpu'
            fallback = (
                ov_voice_error
                or ggml_gpt_error
                or voice_error
                or gpt_error
                or trt_error
                or (trt_encoder.fallback_reason if trt_encoder else acceleration['fallback'])
            )
            if trt_gpt and trt_gpt.graph_error: fallback=fallback or trt_gpt.graph_error
            acceleration['calls'] += (
                ((trt_gpt.prefill.calls + trt_gpt.step.calls) if trt_gpt else 0)
                + (trt_voice.calls if trt_voice else 0)
                + ((ggml_gpt.prefill_calls + ggml_gpt.step_calls) if ggml_gpt else 0)
                + (ov_voice.calls if ov_voice else 0)
            )
            emit(
                "done",
                referenceFeatures=reference_features.stats if reference_features else None,
                graphState=trt_gpt.binding_state() if trt_gpt and os.environ.get('SOVITSKIT_GRAPH_AUDIT')=='1' else None,
                id=req['id'],
                accelerationRequested=config.get("acceleration", "none"),
                accelerationUsed=used,
                accelerationSetupMs=acceleration["setupMs"],
                accelerationCalls=trt_calls or acceleration["calls"],
                trtSpeakerCalls=trt_calls,
                trtSpeakerFallbackCalls=trt_fallbacks,
                fallbackReason=fallback,
                speakerEmbeddingCalls=counts["calls"],
                speakerEmbeddingMs=counts["ms"],
                speakerEmbeddingCacheHits=counts['hits'],
                profile=profile.copy() if (profiling or trt_gpt or trt_voice or ggml_gpt or ov_voice) else None,
                igpuDevice=igpu_device,
                ovSovitsDevice=ov_sovits_device,
                ovSovitsPrecision=ov_sovits_precision,
                rssMiB=_process_rss_mib(),
                torchPeakAllocatedBytes=torch.cuda.max_memory_allocated() if cuda else None,
                torchAllocatedDeltaBytes=torch.cuda.memory_allocated() - before if cuda else None,
                torchReservedBytes=torch.cuda.memory_reserved() if cuda else None,
                torchAllocatedBytes=torch.cuda.memory_allocated() if cuda else None,
            )
    finally:
        if ggml_gpt is not None and hasattr(ggml_gpt, "close"):
            ggml_gpt.close()
        if ov_voice is not None and hasattr(ov_voice, "close"):
            ov_voice.close()
        if tts.t2s_accel is not None:
            tts.t2s_accel.close()

if __name__ == "__main__":
    try:
        main()
    except (Exception,ReferenceResourceFailure) as exc:
        traceback.print_exc(file=sys.stderr)
        emit("error", message=str(exc))
        sys.exit(1)
