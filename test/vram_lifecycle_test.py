"""MIT. Pure CPU tests for lossless VRAM lifecycle compression; never touches GPU/CUDA."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".sovitskit" / "runtimes" / "gpt-sovits" / "source"
if not SOURCE.is_dir():
    raise unittest.SkipTest("Prepared local GPT-SoVITS runtime source not found under .sovitskit/runtimes/gpt-sovits/source")
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "GPT_SoVITS"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import worker


def _import_tts():
    orig_cwd = os.getcwd()
    os.chdir(SOURCE)
    try:
        from TTS_infer_pack import TTS as upstream
        return upstream
    finally:
        os.chdir(orig_cwd)


class _DeviceTrackerModule(nn.Module):
    """Records .to() and .half() calls without ever touching real CUDA."""
    def __init__(self, name, tensor=None):
        super().__init__()
        self._tracker_name = name
        self.weight = nn.Parameter(tensor if tensor is not None else torch.randn(4, 4, dtype=torch.float32))
        self.moves = []
        self.half_calls = 0
        self.fake_device = "cpu"

    def to(self, *args, **kwargs):
        dev = kwargs.get("device")
        dtype = kwargs.get("dtype")
        for a in args:
            if isinstance(a, (str, torch.device)):
                dev = str(a)
            elif isinstance(a, torch.dtype):
                dtype = a
        if dev is not None:
            self.moves.append(str(dev))
            self.fake_device = str(dev)
        if dtype is not None:
            self.weight.data = self.weight.data.to(dtype=dtype)
        return self

    def half(self):
        self.half_calls += 1
        self.weight.data = self.weight.data.half()
        return self


class TestWorkerBuildConfigAndRestore(unittest.TestCase):
    def _base_config(self, **overrides):
        cfg = {
            "device": "cuda",
            "acceleration": "trt-gpt-sovits",
            "models": {
                "gpt": "g.ckpt",
                "sovits": "s.pth",
                "bert": "b_dir",
                "hubert": "h_dir",
            },
        }
        cfg.update(overrides)
        return cfg

    def test_build_tts_config_dict_modes_and_diagnostics(self):
        c1 = worker.build_tts_config_dict(self._base_config(), env={})
        self.assertTrue(c1["defer_t2s_transformer_to_cpu"])
        self.assertTrue(c1["defer_vits_trt_parts_to_cpu"])
        self.assertTrue(c1["defer_reference_models_to_cpu"])
        self.assertEqual(c1["bert_device"], "cuda")
        self.assertEqual(c1["bert_cpu_dtype"], "bf16")

        c_gpt_only = worker.build_tts_config_dict(self._base_config(acceleration="trt-gpt"), env={})
        self.assertTrue(c_gpt_only["defer_t2s_transformer_to_cpu"])
        self.assertFalse(c_gpt_only["defer_vits_trt_parts_to_cpu"])
        self.assertTrue(c_gpt_only["defer_reference_models_to_cpu"])

        c_diag = worker.build_tts_config_dict(
            self._base_config(),
            env={"SOVITSKIT_CHECK_GPT": "1", "SOVITSKIT_CAPTURE_SOVITS": "1"},
        )
        self.assertFalse(c_diag["defer_t2s_transformer_to_cpu"])
        self.assertFalse(c_diag["defer_vits_trt_parts_to_cpu"])
        self.assertTrue(c_diag["defer_reference_models_to_cpu"])

        c_bert_cpu = worker.build_tts_config_dict(
            self._base_config(bertDevice="cpu", bertCpuDtype="fp32"),
            env={},
        )
        self.assertEqual(c_bert_cpu["bert_device"], "cpu")
        self.assertEqual(c_bert_cpu["bert_cpu_dtype"], "fp32")

        c_cpu = worker.build_tts_config_dict(self._base_config(device="cpu", acceleration="none"), env={})
        self.assertFalse(c_cpu["defer_t2s_transformer_to_cpu"])
        self.assertFalse(c_cpu["defer_vits_trt_parts_to_cpu"])
        self.assertFalse(c_cpu["defer_reference_models_to_cpu"])
        self.assertEqual(c_cpu["bert_device"], "cpu")

        self.assertEqual(worker.resolve_g2pw_device({"device": "cuda"}, env={}), "cpu")
        self.assertEqual(worker.resolve_g2pw_device({"device": "cuda", "g2pwDevice": "cuda"}, env={}), "cuda")
        self.assertEqual(worker.resolve_g2pw_device({"device": "cuda", "g2pwDevice": "cpu"}, env={"SOVITSKIT_G2PW_DEVICE": "cuda"}), "cpu")
        self.assertEqual(worker.resolve_g2pw_device({"device": "cpu", "g2pwDevice": "cuda"}, env={"SOVITSKIT_G2PW_DEVICE": "cuda"}), "cpu")

        # Default CUDA (Tier A): g2pwDevice=cpu -> onnxCpuOnly=True, bertDevice=cuda -> bertCpuDtype=None
        t_tier_a = worker.resolve_ready_device_telemetry(
            self._base_config(),
            SimpleNamespace(bert_device="cuda", bert_cpu_dtype="bf16"),
            c1,
            worker.resolve_g2pw_device(self._base_config(), env={}),
        )
        self.assertEqual(t_tier_a, {"bertDevice": "cuda", "bertCpuDtype": None, "g2pwDevice": "cpu", "onnxCpuOnly": True})

        # Explicit g2pwDevice=cuda -> onnxCpuOnly=False
        cfg_g2pw_cuda = self._base_config(g2pwDevice="cuda")
        t_g2pw_cuda = worker.resolve_ready_device_telemetry(
            cfg_g2pw_cuda,
            SimpleNamespace(bert_device="cuda", bert_cpu_dtype="bf16"),
            c1,
            worker.resolve_g2pw_device(cfg_g2pw_cuda, env={}),
        )
        self.assertEqual(t_g2pw_cuda, {"bertDevice": "cuda", "bertCpuDtype": None, "g2pwDevice": "cuda", "onnxCpuOnly": False})

        # Tier B (bertDevice=cpu, default bf16) -> bertCpuDtype="bf16", onnxCpuOnly=True
        cfg_tier_b = self._base_config(bertDevice="cpu")
        c_tier_b = worker.build_tts_config_dict(cfg_tier_b, env={})
        t_tier_b = worker.resolve_ready_device_telemetry(
            cfg_tier_b,
            SimpleNamespace(bert_device="cpu", bert_cpu_dtype="bf16"),
            c_tier_b,
            worker.resolve_g2pw_device(cfg_tier_b, env={}),
        )
        self.assertEqual(t_tier_b, {"bertDevice": "cpu", "bertCpuDtype": "bf16", "g2pwDevice": "cpu", "onnxCpuOnly": True})

    def test_restore_deferred_models_moves_and_halves(self):
        t2s = _DeviceTrackerModule("t2s")
        vits = _DeviceTrackerModule("vits")
        tts = SimpleNamespace(t2s_model=t2s, vits_model=vits)

        self.assertTrue(worker.restore_deferred_t2s_model(tts, "cuda", is_half=True))
        self.assertEqual(t2s.moves, ["cuda"])
        self.assertEqual(t2s.half_calls, 1)
        self.assertEqual(t2s.weight.dtype, torch.float16)

        self.assertTrue(worker.restore_deferred_vits_model(tts, "cuda", is_half=True))
        self.assertEqual(vits.moves, ["cuda"])
        self.assertEqual(vits.half_calls, 1)
        self.assertEqual(vits.weight.dtype, torch.float16)

    def test_lazy_restore_t2s_fallback_matches_dtype(self):
        class FakeFallback(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(4, 4)

            def process_prompt(self, x):
                return self.lin(x)

        h = nn.Linear(4, 4)  # float32
        fb = FakeFallback()  # float32
        wrapper = worker._LazyRestoreT2SFallback(SimpleNamespace(h=h), fb)
        x_half = torch.randn(1, 4, dtype=torch.float16)
        out = wrapper.process_prompt(x_half)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(h.weight.dtype, torch.float16)
        self.assertEqual(fb.lin.weight.dtype, torch.float16)


class TestDeferredInitializationInTTS(unittest.TestCase):
    def test_tts_config_defaults_and_options(self):
        upstream = _import_tts()
        cfg_default = upstream.TTS_Config({"custom": dict(device="cpu", is_half=False, version="v2ProPlus")})
        self.assertFalse(cfg_default.defer_t2s_transformer_to_cpu)
        self.assertFalse(cfg_default.defer_vits_trt_parts_to_cpu)
        self.assertFalse(cfg_default.defer_reference_models_to_cpu)
        self.assertEqual(str(cfg_default.bert_device), "cpu")
        self.assertEqual(cfg_default.bert_cpu_dtype, "bf16")

        cfg_custom = upstream.TTS_Config({
            "custom": dict(
                device="cpu",
                is_half=False,
                version="v2ProPlus",
                defer_t2s_transformer_to_cpu=True,
                defer_vits_trt_parts_to_cpu=True,
                defer_reference_models_to_cpu=True,
                bert_device="cpu",
                bert_cpu_dtype="fp32",
            )
        })
        self.assertTrue(cfg_custom.defer_t2s_transformer_to_cpu)
        self.assertTrue(cfg_custom.defer_vits_trt_parts_to_cpu)
        self.assertTrue(cfg_custom.defer_reference_models_to_cpu)
        self.assertEqual(str(cfg_custom.bert_device), "cpu")
        self.assertEqual(cfg_custom.bert_cpu_dtype, "fp32")

    def test_init_t2s_weights_defers_transformer_h_to_cpu(self):
        upstream = _import_tts()
        torch.manual_seed(7)
        codebook_w = torch.randn(500, 16, dtype=torch.float32)

        class FakeInner(nn.Module):
            def __init__(self):
                super().__init__()
                self.h = _DeviceTrackerModule("h")
                self.bert_proj = _DeviceTrackerModule("bert_proj")
                self.ar_text_embedding = _DeviceTrackerModule("ar_text_embedding")
                self.ar_text_position = _DeviceTrackerModule("ar_text_position")
                self.ar_audio_embedding = _DeviceTrackerModule("ar_audio_embedding", codebook_w.clone())
                self.ar_audio_position = _DeviceTrackerModule("ar_audio_position")
                self.ar_predict_layer = _DeviceTrackerModule("ar_predict_layer")

        class FakeT2SLightning(nn.Module):
            def __init__(self, config, output_dir, is_train=False):
                super().__init__()
                self.model = FakeInner()

            def load_state_dict(self, sd):
                return None

            def half(self):
                for m in self.model.children():
                    m.half()
                return self

        tts_obj = object.__new__(upstream.TTS)
        tts_obj.t2s_accel = None
        tts_obj.configs = SimpleNamespace(
            t2s_weights_path="fake.ckpt",
            device="cuda",
            is_half=True,
            version="v2ProPlus",
            mute_tokens={"v2ProPlus": 486},
            defer_t2s_transformer_to_cpu=True,
            save_configs=lambda: None,
        )

        load_calls = []
        sim_to_calls = []
        orig_tensor_to = torch.Tensor.to

        def fake_load(path, map_location=None, weights_only=False):
            load_calls.append(map_location)
            return {"config": {"data": {"max_sec": 54}}, "weight": {}}

        def fake_tensor_to(self_t, *args, **kwargs):
            if args and str(args[0]) == "cuda":
                sim_to_calls.append("cuda")
                return self_t
            return orig_tensor_to(self_t, *args, **kwargs)

        fake_mod = SimpleNamespace(Text2SemanticLightningModule=FakeT2SLightning)
        with patch.dict(sys.modules, {"AR.models.t2s_lightning_module": fake_mod}), \
             patch.object(torch, "load", side_effect=fake_load), \
             patch.object(torch.Tensor, "to", fake_tensor_to):
            tts_obj.init_t2s_weights("fake.ckpt")

        self.assertEqual(load_calls, ["cpu"])
        inner = tts_obj.t2s_model.model
        # Transformer h must NEVER move to CUDA!
        self.assertEqual(inner.h.moves, [])
        self.assertEqual(inner.h.fake_device, "cpu")
        # Only the 6 small active submodules move to CUDA and are half
        for name in (
            "bert_proj",
            "ar_text_embedding",
            "ar_text_position",
            "ar_audio_embedding",
            "ar_audio_position",
            "ar_predict_layer",
        ):
            sub = getattr(inner, name)
            self.assertEqual(sub.moves, ["cuda"], f"{name} should move to cuda")
            self.assertEqual(sub.weight.dtype, torch.float16)
        # mute_emb_sim_matrix computed on CPU from half codebook and moved to cuda
        expected_cb = codebook_w.half().float()
        expected_sim = F.cosine_similarity(expected_cb[486].unsqueeze(0), expected_cb, dim=-1)
        self.assertTrue(torch.allclose(tts_obj.configs.mute_emb_sim_matrix, expected_sim))
        self.assertIn("cuda", sim_to_calls)

    def test_init_vits_weights_defers_trt_parts_and_ref_layers_to_cpu(self):
        upstream = _import_tts()

        class FakeEncP(nn.Module):
            def __init__(self):
                super().__init__()
                self.ssl_proj = _DeviceTrackerModule("enc_p.ssl_proj")
                self.encoder2 = _DeviceTrackerModule("enc_p.encoder2")
                self.proj = _DeviceTrackerModule("enc_p.proj")

            def half(self):
                for c in self.children():
                    c.half()
                return self

        class FakeVits(nn.Module):
            def __init__(self, *a, **kw):
                super().__init__()
                self.enc_q = _DeviceTrackerModule("enc_q")
                self.enc_p = FakeEncP()
                self.flow = _DeviceTrackerModule("flow")
                self.dec = _DeviceTrackerModule("dec")
                self.quantizer = _DeviceTrackerModule("quantizer")
                self.ssl_proj = _DeviceTrackerModule("ssl_proj")
                self.ref_enc = _DeviceTrackerModule("ref_enc")
                self.sv_emb = _DeviceTrackerModule("sv_emb")
                self.ge_to512 = _DeviceTrackerModule("ge_to512")
                self.prelu = _DeviceTrackerModule("prelu")
                self._ge_hits = 0

            def load_state_dict(self, sd, strict=False):
                return SimpleNamespace(missing_keys=[], unexpected_keys=[])

            def half(self):
                for c in self.children():
                    c.half()
                return self

            def _resolve_ge(self, refer, sv_emb):
                self._ge_hits += 1
                if self._ge_hits == 1:
                    # Simulate cache miss moving ref layers onto cuda
                    self.ref_enc.to("cuda")
                    self.sv_emb.to("cuda")
                return "ge", "ge512"

        tts_obj = object.__new__(upstream.TTS)
        tts_obj.configs = SimpleNamespace(
            vits_weights_path="fake.pth",
            default_configs={"v2ProPlus": {"vits_weights_path": "fake.pth"}},
            device="cuda",
            is_half=True,
            use_vocoder=False,
            defer_vits_trt_parts_to_cpu=True,
            update_version=lambda v: None,
            save_configs=lambda: None,
        )
        tts_obj.init_sv_model = lambda: None
        fake_ckpt = {
            "config": {
                "data": {"filter_length": 2048, "sampling_rate": 32000, "hop_length": 640, "win_length": 2048, "n_speakers": 300},
                "train": {"segment_size": 20480},
                "model": {},
            },
            "weight": {"enc_p.text_embedding.weight": torch.zeros(732, 192)},
        }

        with patch.object(upstream, "get_sovits_version_from_path_fast", return_value=("v2", "v2ProPlus", False)), \
             patch.object(upstream, "load_sovits_new", return_value=fake_ckpt), \
             patch.object(upstream, "SynthesizerTrn", FakeVits):
            tts_obj.init_vits_weights("fake.pth")

        vits = tts_obj.vits_model
        self.assertFalse(hasattr(vits, "enc_q"))
        # Only quantizer and enc_p.proj moved to CUDA
        self.assertEqual(vits.quantizer.moves, ["cuda"])
        self.assertEqual(vits.enc_p.proj.moves, ["cuda"])
        # TRT-replaced and reference projection layers NEVER moved to CUDA at init
        for part in (vits.enc_p.ssl_proj, vits.enc_p.encoder2, vits.flow, vits.dec, vits.ssl_proj, vits.ref_enc, vits.sv_emb, vits.ge_to512, vits.prelu):
            self.assertEqual(part.moves, [], f"{part._tracker_name} must stay on CPU at init")
            self.assertEqual(part.weight.dtype, torch.float16)

        # Verify _resolve_ge wrapper offloads ref layers on miss and does not flush on hit
        empty_calls = []
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.append(1)):
            # Patch parameter device inspection to check tracker's fake_device
            orig_params = nn.Module.parameters

            class _FakeDev:
                def __init__(self, t):
                    self.type = t

            def fake_params(mod, recurse=True):
                if isinstance(mod, _DeviceTrackerModule):
                    yield SimpleNamespace(device=_FakeDev("cuda" if mod.fake_device == "cuda" else "cpu"))
                else:
                    yield from orig_params(mod, recurse=recurse)

            with patch.object(nn.Module, "parameters", fake_params):
                # Call 1 (miss): ref_enc/sv_emb move to cuda inside _resolve_ge -> offloaded back to cpu + empty_cache
                self.assertEqual(vits._resolve_ge(None, None), ("ge", "ge512"))
                self.assertEqual(vits.ref_enc.fake_device, "cpu")
                self.assertEqual(vits.sv_emb.fake_device, "cpu")
                self.assertEqual(len(empty_calls), 1)
                # Call 2 (cache hit): nothing moved to cuda -> no extra empty_cache
                self.assertEqual(vits._resolve_ge(None, None), ("ge", "ge512"))
                self.assertEqual(len(empty_calls), 1)

    def test_deferred_cnhuhbert_and_sv_model_zero_startup_gpu_and_on_demand_offload(self):
        upstream = _import_tts()

        # 1. CNHuBERT stays on CPU at init; moves to CUDA and immediately back to CPU in _set_prompt_semantic
        created_huberts = []

        class FakeCNHubert(_DeviceTrackerModule):
            def __init__(self, path):
                super().__init__("cnhubert")
                created_huberts.append(self)

            def model(self, x):
                self.ran_on = self.fake_device
                self.ran_dtype = self.weight.dtype
                return {"last_hidden_state": torch.zeros(1, 4, 8)}

        tts_obj = object.__new__(upstream.TTS)
        tts_obj.configs = SimpleNamespace(
            device="cuda",
            is_half=True,
            sampling_rate=32000,
            defer_reference_models_to_cpu=True,
            defer_vits_trt_parts_to_cpu=True,
        )
        tts_obj.prompt_cache = {}
        ssl_proj = _DeviceTrackerModule("ssl_proj")
        tts_obj.vits_model = SimpleNamespace(
            ssl_proj=ssl_proj,
            extract_latent=lambda feat: torch.zeros(1, 1, 4, dtype=torch.long),
        )

        with patch.dict(sys.modules, {"feature_extractor.cnhubert": SimpleNamespace(CNHubert=FakeCNHubert)}):
            tts_obj.init_cnhuhbert_weights("fake_hubert")

        hubert = tts_obj.cnhuhbert_model
        self.assertEqual(hubert.moves, [])
        self.assertEqual(hubert.fake_device, "cpu")

        empty_calls = []
        orig_tensor_to = torch.Tensor.to

        def fake_tensor_to(self_t, *args, **kwargs):
            if args and str(args[0]) == "cuda":
                return self_t
            return orig_tensor_to(self_t, *args, **kwargs)

        with patch.object(upstream, "load_audio_gpu", return_value=(torch.zeros(1, 64000), 16000)), \
             patch.object(torch.Tensor, "to", fake_tensor_to), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.append(1)):
            tts_obj._set_prompt_semantic("ref.wav")

        self.assertEqual(hubert.ran_on, "cuda")
        self.assertEqual(hubert.ran_dtype, torch.float16)
        self.assertEqual(hubert.moves, ["cuda", "cpu"])
        self.assertEqual(hubert.fake_device, "cpu")
        self.assertEqual(ssl_proj.moves, ["cpu"])
        self.assertEqual(len(empty_calls), 1)

        # 2. SV model constructs on CPU (0 GPU), moves on-demand in compute_embedding3, then offloads back to CPU
        sv_inits = []

        class FakeSV:
            def __init__(self, device, is_half):
                sv_inits.append((device, is_half))
                self.is_half = is_half
                self.embedding_model = _DeviceTrackerModule("sv_emb_model")
                self.ran_state = []

            def compute_embedding3(self, wav):
                self.ran_state.append((self.embedding_model.fake_device, self.embedding_model.weight.dtype, self.is_half))
                return torch.ones(1, 8)

        tts_obj.sv_model = None
        with patch.dict(sys.modules, {"sv": SimpleNamespace(SV=FakeSV)}):
            tts_obj.init_sv_model()

        self.assertEqual(sv_inits, [("cpu", False)])
        self.assertTrue(tts_obj.sv_model.is_half)
        self.assertEqual(tts_obj.sv_model.embedding_model.moves, [])

        sv_empty_calls = []
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "empty_cache", side_effect=lambda: sv_empty_calls.append(1)):
            out = tts_obj.sv_model.compute_embedding3(torch.zeros(1, 16000))

        self.assertEqual(out.shape, (1, 8))
        self.assertEqual(tts_obj.sv_model.ran_state, [("cuda", torch.float16, True)])
        self.assertEqual(tts_obj.sv_model.embedding_model.moves, ["cuda", "cpu"])
        self.assertEqual(tts_obj.sv_model.embedding_model.fake_device, "cpu")
        self.assertEqual(len(sv_empty_calls), 1)

    def test_init_bert_weights_cpu_bf16_and_fp32_never_touches_cuda(self):
        upstream = _import_tts()
        for cpu_dtype, expected_torch_dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            fake_bert = _DeviceTrackerModule("bert")
            tts_obj = object.__new__(upstream.TTS)
            tts_obj.configs = SimpleNamespace(
                device="cuda",
                is_half=True,
                bert_device="cpu",
                bert_cpu_dtype=cpu_dtype,
            )
            with patch.object(upstream.AutoTokenizer, "from_pretrained", return_value="tok"), \
                 patch.object(upstream.AutoModelForMaskedLM, "from_pretrained", return_value=fake_bert):
                tts_obj.init_bert_weights("fake_bert")
            self.assertEqual(fake_bert.moves, ["cpu"])
            self.assertNotIn("cuda", fake_bert.moves)
            self.assertEqual(fake_bert.weight.dtype, expected_torch_dtype)

    def test_streaming_multi_sentence_prefetch_and_clear_on_finish_and_cancel(self):
        upstream = _import_tts()

        class FakePreprocessor:
            def __init__(self):
                self.prefetched = []
                self.extract_calls = []
                self.cleared = 0

            def pre_seg_text(self, text, lang, method):
                return ["第一句。", "第二句。", "第三句。"]

            def prefetch_texts(self, texts, lang, version):
                self.prefetched.append((list(texts), lang, version))

            def get_prefetched_or_extract(self, text, lang, version):
                self.extract_calls.append(text)
                return [1, 2, 3], torch.zeros(1024, 3), text

            def segment_and_extract_feature_for_text(self, text, lang, version):
                raise AssertionError("Should use get_prefetched_or_extract when available")

            def clear_prefetch(self):
                self.cleared += 1

        def _make_tts(pre):
            tts_obj = object.__new__(upstream.TTS)
            tts_obj.configs = SimpleNamespace(
                device=torch.device("cpu"),
                is_half=False,
                version="v2ProPlus",
                languages=["zh"],
                use_vocoder=False,
                sampling_rate=32000,
                hz=50,
                max_sec=10,
                mute_emb_sim_matrix=None,
            )
            tts_obj.precision = torch.float32
            tts_obj.is_v2pro = False
            tts_obj.text_preprocessor = pre
            tts_obj.prompt_cache = {
                "ref_audio_path": "ref.wav",
                "prompt_semantic": torch.zeros(4, dtype=torch.long),
                "refer_spec": [(torch.zeros(1, 704, 8), None)],
                "prompt_text": "参考。",
                "prompt_lang": "zh",
                "phones": [1, 2],
                "bert_features": torch.zeros(1024, 2),
                "norm_text": "参考。",
                "aux_ref_audio_paths": [],
            }

            def fake_infer_panel(*a, **kw):
                yield torch.zeros(1, 4, dtype=torch.long), True

            tts_obj.t2s_model = SimpleNamespace(
                model=SimpleNamespace(
                    infer_panel_naive=fake_infer_panel,
                    infer_panel=fake_infer_panel,
                )
            )
            tts_obj.vits_model = SimpleNamespace(
                upsample_rates=[2],
                semantic_frame_rate="25hz",
                decode_streaming=lambda *a, **kw: (torch.zeros(1, 1, 64), torch.zeros(1, 8, 8), None),
            )
            tts_obj.empty_cache = lambda: None
            return tts_obj

        # Full consumption
        pre = FakePreprocessor()
        tts_obj = _make_tts(pre)
        chunks = list(tts_obj.run(dict(
            text="第一句。第二句。第三句。",
            text_lang="zh",
            ref_audio_path="ref.wav",
            prompt_text="参考。",
            prompt_lang="zh",
            streaming_mode=True,
            parallel_infer=False,
            split_bucket=False,
            batch_size=1,
            fragment_interval=0.0,
        )))
        self.assertGreater(len(chunks), 0)
        self.assertEqual(pre.prefetched, [(["第二句。", "第三句。"], "zh", "v2ProPlus")])
        self.assertEqual(pre.extract_calls, ["第一句。", "第二句。", "第三句。"])
        self.assertEqual(pre.cleared, 1)

        # Early close (cancellation) must still call clear_prefetch
        pre2 = FakePreprocessor()
        tts_obj2 = _make_tts(pre2)
        gen = tts_obj2.run(dict(
            text="第一句。第二句。第三句。",
            text_lang="zh",
            ref_audio_path="ref.wav",
            prompt_text="参考。",
            prompt_lang="zh",
            streaming_mode=True,
            parallel_infer=False,
            split_bucket=False,
            batch_size=1,
            fragment_interval=0.0,
        ))
        first_chunk = next(gen)
        self.assertEqual(first_chunk[0], 32000)
        gen.close()
        self.assertEqual(pre2.prefetched, [(["第二句。", "第三句。"], "zh", "v2ProPlus")])
        self.assertEqual(pre2.cleared, 1)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    assert not torch.cuda.is_initialized(), "CPU tests must never initialize CUDA!"
    sys.exit(not result.result.wasSuccessful())
