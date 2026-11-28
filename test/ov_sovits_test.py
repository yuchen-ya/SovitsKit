"""MIT. Pure-CPU zero-dep unit tests for OpenVINO SoVITS, iGPU worker integration, and reference-cache skip-load."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import reference_cache
    _HAS_TORCH = True
except ImportError:
    np = None
    torch = None
    nn = None
    reference_cache = None
    _HAS_TORCH = False

import ov_sovits
import prepare_ov_sovits
import worker


class _FakePort:
    def __init__(self, name, element_type="<Type: 'float32'>"):
        self.any_name = name
        self.element_type = element_type


class _FakeInferRequest:
    def __init__(self, name, compiled):
        self.name = name
        self.compiled = compiled
        self.last_feed = None

    def infer(self, feed):
        self.last_feed = {k: (v.shape, str(v.dtype)) for k, v in feed.items()}
        if self.name == "encoder":
            y = feed["y"].astype(np.float32)
            encoded = y * 2.0
            mask = np.ones((y.shape[0], 1, y.shape[2]), dtype=np.float32)
            return {
                self.compiled.outputs[0]: encoded,
                self.compiled.outputs[1]: mask,
            }
        if self.name == "flow_decoder":
            z = feed["latent"].astype(np.float32)
            m = feed["mask"].astype(np.float32)
            audio = z[:, :1, :] * m * 3.0
            return {self.compiled.outputs[0]: audio}
        raise AssertionError(self.name)


class _FakeCompiledModel:
    def __init__(self, name, input_elem_type="<Type: 'float32'>"):
        self.name = name
        if name == "encoder":
            self.inputs = [
                _FakePort("y", input_elem_type),
                _FakePort("text", "<Type: 'int64_t'>"),
                _FakePort("ge", input_elem_type),
            ]
            self.outputs = [_FakePort("encoded"), _FakePort("mask")]
        elif name == "flow_decoder":
            self.inputs = [
                _FakePort("latent", input_elem_type),
                _FakePort("mask", input_elem_type),
                _FakePort("ge", input_elem_type),
            ]
            self.outputs = [_FakePort("audio")]
        else:
            raise AssertionError(name)
        self.requests = []

    def create_infer_request(self):
        req = _FakeInferRequest(self.name, self)
        self.requests.append(req)
        return req


class _FakeOvCore:
    def __init__(self, devices=None, device_props=None, input_elem_type="<Type: 'float32'>"):
        self.available_devices = list(devices or ["CPU"])
        self.device_props = dict(device_props or {"CPU": {"FULL_DEVICE_NAME": "Mock Ryzen CPU"}})
        self.input_elem_type = input_elem_type
        self.set_properties = []
        self.compiled = []

    def set_property(self, props):
        self.set_properties.append(dict(props))

    def get_property(self, device, prop):
        props = self.device_props.get(device, {})
        if prop in props:
            return props[prop]
        raise RuntimeError(f"Unknown property {prop} for {device}")

    def read_model(self, path):
        return Path(path).stem

    def compile_model(self, model_name, device, config):
        cm = _FakeCompiledModel(model_name, input_elem_type=self.input_elem_type)
        self.compiled.append((model_name, device, dict(config), cm))
        return cm


def _make_fake_vits_model():
    class FakeEncP(nn.Module):
        def __init__(self):
            super().__init__()
            self.out_channels = 8
            self.ssl_proj = nn.Conv1d(16, 16, 1)
            self.encoder2 = nn.Conv1d(16, 16, 1)
            self.proj = nn.Conv1d(16, 16, 1)
            self.fallback_hits = 0

        def forward(
            self,
            y,
            yl,
            text,
            tl,
            ge,
            speed=1,
            test=None,
            result_length=None,
            overlap_frames=None,
            padding_length=None,
        ):
            self.fallback_hits += 1
            x = self.ssl_proj(y)
            mask = torch.ones((y.shape[0], 1, y.shape[2]), dtype=y.dtype, device=y.device)
            stats = self.proj(x) * mask
            m, logs = torch.split(stats, self.out_channels, dim=1)
            return x, m, logs, mask, x, mask

    class FakeFlow(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Conv1d(8, 8, 1)
            self.calls = 0

        def forward(self, x, x_mask, g=None, reverse=False):
            self.calls += 1
            return x * x_mask * 3.0

    class FakeDec(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Conv1d(8, 1, 1)
            self.calls = 0

        def forward(self, x, g=None):
            self.calls += 1
            return x[:, :1, :]

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc_p = FakeEncP()
            self.flow = FakeFlow()
            self.dec = FakeDec()

        def _flow_and_decode(self, z_p, y_mask, ge):
            z = self.flow(z_p, y_mask, g=ge, reverse=True)
            return self.dec(z * y_mask, g=ge)

    return FakeModel().eval()


def _make_manifest_dir(root: Path):
    source_mod = root / "source" / "GPT_SoVITS" / "module"
    source_mod.mkdir(parents=True)
    for name in ov_sovits.UPSTREAM_SOURCES:
        (source_mod / name).write_text(f"# {name}\n", encoding="utf8")
    sovits_pth = root / "voice.pth"
    sovits_pth.write_bytes(b"fake-sovits-weights")

    art_dir = root / "ov-sovits"
    art_dir.mkdir()
    models_map = {}
    for name in ov_sovits.REQUIRED_MODELS:
        p = art_dir / name
        p.write_bytes(f"fake-{name}".encode("utf8"))
        models_map[name] = ov_sovits.sha256(p)

    config = {
        "device": "igpu",
        "acceleration": "ggml-ov",
        "source": str(root / "source"),
        "stateDir": str(root / "state"),
        "threads": 4,
        "ovSovitsDevice": "cpu",
        "ovSovitsPrecision": "f32",
        "models": {
            "gpt": str(root / "voice.ckpt"),
            "sovits": str(sovits_pth),
            "bert": str(root / "bert"),
            "hubert": str(root / "hubert"),
        },
    }
    manifest = {
        "identity": ov_sovits.identity(config),
        "validated": True,
        "models": models_map,
        "modules": {},
    }
    (art_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return art_dir, config, manifest


def _make_stub_model():
    return SimpleNamespace(
        enc_p=SimpleNamespace(forward=lambda *a, **kw: None),
        flow=SimpleNamespace(forward=lambda *a, **kw: None),
        dec=SimpleNamespace(forward=lambda *a, **kw: None),
        _flow_and_decode=lambda *a, **kw: None,
    )


class TestOvDeviceSelectionAndManifestValidation(unittest.TestCase):
    def test_resolve_ov_device_prefers_integrated_and_refuses_discrete_in_igpu_mode(self):
        core_dual = _FakeOvCore(
            devices=["CPU", "GPU.0", "GPU.1"],
            device_props={
                "CPU": {"FULL_DEVICE_NAME": "AMD Ryzen 7 9700X"},
                "GPU.0": {"FULL_DEVICE_NAME": "NVIDIA GeForce RTX 5080 (dGPU)", "DEVICE_TYPE": "Type.DISCRETE"},
                "GPU.1": {"FULL_DEVICE_NAME": "gfx1036 (iGPU)", "DEVICE_TYPE": "Type.INTEGRATED"},
            },
        )
        self.assertEqual(ov_sovits.resolve_ov_device(core_dual, "cpu", "igpu"), "CPU")
        self.assertEqual(ov_sovits.resolve_ov_device(core_dual, "gpu", "igpu"), "GPU.1")

        core_dgpu_only = _FakeOvCore(
            devices=["CPU", "GPU.0"],
            device_props={
                "CPU": {"FULL_DEVICE_NAME": "AMD Ryzen 7 9700X"},
                "GPU.0": {"FULL_DEVICE_NAME": "NVIDIA GeForce RTX 5080 (dGPU)", "DEVICE_TYPE": "Type.DISCRETE"},
            },
        )
        with self.assertRaisesRegex(RuntimeError, "refusing discrete GPU"):
            ov_sovits.resolve_ov_device(core_dgpu_only, "gpu", "igpu")

        with self.assertRaises(ValueError):
            ov_sovits.resolve_ov_device(core_dual, "tpu", "igpu")

    def test_manifest_and_checksum_validation_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            art_dir, config, manifest = _make_manifest_dir(root)
            model = _make_stub_model()

            # Valid baseline loads cleanly (without requiring torch/numpy when compiled_model inputs are skipped)
            if _HAS_TORCH:
                mods = ov_sovits.OvSovitsModules(art_dir, config, model, core=_FakeOvCore())
                self.assertEqual(mods.precision, "f32")
                self.assertEqual(mods.device_name, "Mock Ryzen CPU")

            # Corrupt ONNX file -> checksum mismatch
            orig_bytes = (art_dir / "encoder.onnx").read_bytes()
            (art_dir / "encoder.onnx").write_bytes(b"tampered")
            with self.assertRaises(ov_sovits.OvCacheCompatibilityError):
                ov_sovits.OvSovitsModules(art_dir, config, _make_stub_model(), core=_FakeOvCore())
            (art_dir / "encoder.onnx").write_bytes(orig_bytes)

            # Unvalidated manifest -> rejected
            bad_manifest = dict(manifest, validated=False)
            (art_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf8")
            with self.assertRaises(ov_sovits.OvCacheCompatibilityError):
                ov_sovits.OvSovitsModules(art_dir, config, _make_stub_model(), core=_FakeOvCore())

            # Identity weights change -> rejected
            (art_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            (root / "voice.pth").write_bytes(b"different-weights")
            with self.assertRaises(ov_sovits.OvCacheCompatibilityError):
                ov_sovits.OvSovitsModules(art_dir, config, _make_stub_model(), core=_FakeOvCore())


@unittest.skipUnless(_HAS_TORCH, "requires torch and numpy")
class TestOvSovitsExecutionAndWeightRelease(unittest.TestCase):
    def test_compile_config_overlap_crossfade_fallback_and_fp16_onnx_casting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            art_dir, config, _ = _make_manifest_dir(root)
            config["ovSovitsPrecision"] = "bf16"
            config["threads"] = 4
            config["ovThreads"] = 6
            core = _FakeOvCore(input_elem_type="<Type: 'float16'>")
            model = _make_fake_vits_model()

            mods = ov_sovits.OvSovitsModules(art_dir, config, model, core=core)
            self.assertEqual(mods.precision, "bf16")
            self.assertEqual(mods.ov_threads, 6)
            self.assertEqual(mods.flow_decoder_max_frames, 160)
            self.assertTrue(mods.fused_flow_decoder)
            # Default CACHE_DIR under stateDir/cache/openvino
            expected_cache = str(root / "state" / "cache" / "openvino")
            self.assertEqual(core.set_properties, [{"CACHE_DIR": expected_cache}])
            for name, dev, cfg, _ in core.compiled:
                self.assertEqual(dev, "CPU")
                self.assertEqual(cfg["PERFORMANCE_HINT"], "LATENCY")
                self.assertEqual(cfg["INFERENCE_PRECISION_HINT"], "bf16")
                self.assertEqual(cfg["INFERENCE_NUM_THREADS"], "6")

            # Encoder call 1 + call 2 with overlap_frames crossfade
            y1 = torch.ones(1, 16, 32, dtype=torch.float32)
            y2 = torch.full((1, 16, 32), 3.0, dtype=torch.float32)
            text = torch.ones(1, 8, dtype=torch.long)
            ge = torch.zeros(1, 16, 1, dtype=torch.float32)
            yl = torch.LongTensor([32])
            tl = torch.LongTensor([8])

            x1, _, _, _, latent1, _ = model.enc_p(y1, yl, text, tl, ge)
            self.assertEqual(core.compiled[0][3].requests[0].last_feed["y"], ((1, 16, 32), "float16"))
            overlap = latent1[:, :, -4:]  # value 2.0
            x2, _, _, _, _, _ = model.enc_p(y2, yl, text, tl, ge, result_length=16, overlap_frames=overlap)

            w = torch.sin(torch.arange(8, dtype=torch.float32) * torch.pi / 8)
            expected_blend = w[:4].view(1, 1, -1) * 6.0 + w[4:].view(1, 1, -1) * 2.0
            self.assertTrue(torch.allclose(x2[:, :, :4], expected_blend, atol=1e-5))
            self.assertEqual(mods.encoder_calls, 2)

            # FlowDecoder in-range (<=160) uses OpenVINO
            z = torch.randn(1, 8, 64)
            m = torch.ones(1, 1, 64)
            out_ov = model._flow_and_decode(z, m, ge)
            self.assertEqual(mods.flow_decoder_calls, 1)
            self.assertEqual(model.flow.calls, 0)
            self.assertTrue(torch.allclose(out_ov, z[:, :1, :] * 3.0, atol=1e-2))

            # FlowDecoder out-of-range (>160) falls back to PyTorch when weights not released
            z_big = torch.randn(1, 8, 161)
            m_big = torch.ones(1, 1, 161)
            out_fb = model._flow_and_decode(z_big, m_big, ge)
            self.assertEqual(mods.fallback_calls, 1)
            self.assertEqual(model.flow.calls, 1)
            self.assertEqual(model.dec.calls, 1)
            self.assertTrue(torch.allclose(out_fb, z_big[:, :1, :] * 3.0, atol=1e-5))

            # Release replaced PyTorch weights -> frees enc_p children (except proj), flow, dec
            released = mods.release_replaced_torch_weights(model)
            self.assertIn("vits.enc_p.ssl_proj", released)
            self.assertIn("vits.enc_p.encoder2", released)
            self.assertNotIn("vits.enc_p.proj", released)
            self.assertIn("vits.flow", released)
            self.assertIn("vits.dec", released)
            self.assertIsNone(model.flow)
            self.assertIsNone(model.dec)
            self.assertIsNotNone(model.enc_p.proj)
            self.assertIsNone(mods._orig_flow)
            self.assertIsNone(mods._orig_dec)

            # Subsequent OpenVINO calls still succeed seamlessly after weight release!
            x3, _, _, _, _, _ = model.enc_p(y1, yl, text, tl, ge)
            self.assertEqual(x3.shape, (1, 16, 32))
            out_after = model._flow_and_decode(z, m, ge)
            self.assertEqual(out_after.shape, (1, 1, 64))
            mods.close()


class TestWorkerIgpuAndReferenceSkipLoad(unittest.TestCase):
    def test_igpu_worker_config_forces_cpu_torch_g2pw_and_bert_bf16(self):
        cfg = {
            "device": "igpu",
            "acceleration": "ggml-ov",
            "g2pwDevice": "cuda",
            "bertDevice": "cuda",
            "models": {"gpt": "g.ckpt", "sovits": "s.pth", "bert": "b_dir", "hubert": "h_dir"},
        }
        self.assertEqual(worker.resolve_torch_device(cfg), "cpu")
        self.assertEqual(worker.resolve_g2pw_device(cfg, env={"SOVITSKIT_G2PW_DEVICE": "cuda"}), "cpu")

        tts_cfg = worker.build_tts_config_dict(cfg, env={})
        self.assertEqual(tts_cfg["device"], "cpu")
        self.assertFalse(tts_cfg["is_half"])
        self.assertEqual(tts_cfg["bert_device"], "cpu")
        self.assertEqual(tts_cfg["bert_cpu_dtype"], "bf16")
        self.assertFalse(tts_cfg["defer_t2s_transformer_to_cpu"])
        self.assertFalse(tts_cfg["defer_vits_trt_parts_to_cpu"])
        self.assertFalse(tts_cfg["defer_reference_models_to_cpu"])

    @unittest.skipUnless(_HAS_TORCH, "requires torch and numpy")
    def test_release_replaced_t2s_weights_frees_h_and_fallback(self):
        h = nn.Linear(8, 8)
        fb = nn.Linear(8, 8)
        tts = SimpleNamespace(t2s_model=SimpleNamespace(model=SimpleNamespace(h=h)))
        ggml_gpt = SimpleNamespace(fallback=fb)

        released = worker.release_replaced_t2s_weights(tts, ggml_gpt, skip_fallback=False)
        self.assertEqual(released, ["t2s.h", "t2s.fallback"])
        self.assertIsNone(tts.t2s_model.model.h)
        self.assertIsNone(ggml_gpt.fallback)

    @unittest.skipUnless(_HAS_TORCH, "requires torch and numpy")
    def test_reference_cache_igpu_probe_and_skip_load_lifecycle(self):
        with tempfile.TemporaryDirectory() as td:
            entry = Path(td) / "ref-entry"

            class FakeVoice:
                def __init__(self):
                    self.calls = 0
                    self.prompt_cache = {}

                def set_ref_audio(self, path):
                    self.calls += 1
                    self.prompt_cache.update(
                        prompt_semantic=torch.arange(4),
                        refer_spec=[(torch.ones(2, 3), torch.zeros(1, 4))],
                        raw_audio=torch.zeros(1, 4),
                        raw_sr=32000,
                        sv_emb=[torch.ones(1, 8)],
                        ref_audio_path=path,
                    )

            id_fn = lambda cfg, audio: {"audio": "abc", "device": cfg["device"]}
            cfg = {"device": "igpu"}
            v1 = FakeVoice()
            c1 = reference_cache.ReferenceFeatures(v1, entry, "igpu", lambda a: id_fn(cfg, a))
            v1.set_ref_audio("ref.wav")
            self.assertEqual(c1.stats["status"], "built")

            # Pre-load probe succeeds even without knowing torchCpuRngBeforeSha256
            probe = reference_cache.probe_reference_cache(entry, cfg, "ref.wav", identity_fn=id_fn)
            self.assertTrue(probe["valid"])
            self.assertTrue(probe["hasSvEmb"])

            # Identity mismatch fails probe
            probe_bad = reference_cache.probe_reference_cache(entry, {"device": "cuda"}, "ref.wav", identity_fn=id_fn)
            self.assertFalse(probe_bad["valid"])

            # Hit on new instance loads tensors to CPU (never fails with device='igpu')
            v2 = FakeVoice()
            c2 = reference_cache.ReferenceFeatures(v2, entry, "igpu", lambda a: id_fn(cfg, a))
            v2.set_ref_audio("ref.wav")
            self.assertEqual(c2.stats["status"], "hit")
            self.assertEqual(v2.calls, 0)
            self.assertEqual(v2.prompt_cache["prompt_semantic"].device.type, "cpu")

            # ReferenceRssLifecycle skips loading HuBERT & SV when probe is valid, and lazy-loads on miss
            load_events = []

            class FakeTTS:
                def __init__(self):
                    self.configs = SimpleNamespace(cnhuhbert_base_path="hubert_dir")
                    self.cnhuhbert_model = None
                    self.sv_model = None
                    self.prompt_cache = {}
                    self.init_cnhuhbert_weights("hubert_dir")
                    self.init_sv_model()

                def init_cnhuhbert_weights(self, path):
                    load_events.append("hubert")
                    self.cnhuhbert_model = nn.Linear(4, 4)

                def init_sv_model(self):
                    load_events.append("sv")
                    emb = nn.Linear(4, 4)
                    self.sv_model = SimpleNamespace(
                        embedding_model=emb,
                        is_half=False,
                        compute_embedding3=lambda wav: torch.full((1, 8), 2.0),
                    )

                def _set_prompt_semantic(self, path):
                    assert self.cnhuhbert_model is not None
                    self.prompt_cache["prompt_semantic"] = torch.zeros(4)

            lc = worker.ReferenceRssLifecycle(cfg, probe_result=probe)
            lc.install_init_hooks(FakeTTS)
            try:
                tts = FakeTTS()
            finally:
                lc.restore_init_hooks(FakeTTS)
            lc.attach(tts)

            self.assertEqual(load_events, [])
            self.assertTrue(lc.skipped_hubert)
            self.assertTrue(lc.skipped_sv)
            self.assertIsNone(tts.cnhuhbert_model)

            # Cached sv_emb in prompt_cache serves compute_embedding3 without loading SV!
            tts.prompt_cache["sv_emb"] = [torch.ones(1, 8)]
            got_cached = tts.sv_model.compute_embedding3(torch.zeros(1, 4))
            self.assertTrue(torch.equal(got_cached, torch.ones(1, 8)))
            self.assertEqual(load_events, [])

            # Cache miss on _set_prompt_semantic + compute_embedding3 transparently lazy-loads both!
            tts.prompt_cache.clear()
            tts._set_prompt_semantic("other.wav")
            got_reloaded = tts.sv_model.compute_embedding3(torch.zeros(1, 4))
            self.assertTrue(torch.equal(got_reloaded, torch.full((1, 8), 2.0)))
            self.assertEqual(load_events, ["hubert", "sv"])

            # Post-request unload frees both HuBERT and SV embedding_model
            tts.prompt_cache["ref_audio_path"] = "other.wav"
            unloaded = lc.unload_after_request(speaker_cache_ready=True)
            self.assertEqual(set(unloaded), {"cnhuhbert", "sv.embedding_model"})
            self.assertIsNone(tts.cnhuhbert_model)
            self.assertIsNone(tts.sv_model.embedding_model)

    def test_prepare_ov_sovits_arg_parser(self):
        args = prepare_ov_sovits.parse_args(["out_dir", "--from-onnx", "src_dir", "--precision", "bf16"])
        self.assertEqual(args.out_dir, "out_dir")
        self.assertEqual(args.from_onnx, "src_dir")
        self.assertEqual(args.precision, "bf16")


if __name__ == "__main__":
    result = unittest.main(exit=False)
    if _HAS_TORCH:
        assert not torch.cuda.is_initialized(), "CPU tests must never initialize CUDA!"
    sys.exit(not result.result.wasSuccessful())
