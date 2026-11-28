"""MIT. Pure CPU tests for SoVITS & lifecycle P0+P1 optimizations; never touches GPU/CUDA."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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

import reference_cache
import trt_sovits
import worker


def _reference_sola(audio_fragments, overlap_len, search_len=320):
    frags = [f.clone() for f in audio_fragments]
    dtype = frags[0].dtype
    for i in range(len(frags) - 1):
        f1 = frags[i].float()
        f2 = frags[i + 1].float()
        w1 = f1[-overlap_len:]
        w2 = f2[: overlap_len + search_len]
        corr_norm = F.conv1d(w2.view(1, 1, -1), w1.view(1, 1, -1)).view(-1)
        corr_den = F.conv1d(w2.view(1, 1, -1) ** 2, torch.ones_like(w1).view(1, 1, -1)).view(-1) + 1e-8
        idx = (corr_norm / corr_den.sqrt()).argmax()
        frags[i] = f1[:-overlap_len]
        f2_ = f2[idx:]
        window = torch.hann_window(overlap_len * 2, device=f1.device, dtype=f1.dtype)
        f2_[:overlap_len] = window[:overlap_len] * f2_[:overlap_len] + window[overlap_len:] * f1[-overlap_len:]
        frags[i + 1] = f2_
    return torch.cat(frags, 0).to(dtype)


def _reference_resampy_gpu_math(audio_tensor, sr0, sr1):
    import resampy
    ratio = float(sr1) / float(sr0)
    scale = min(1.0, ratio)
    n_orig = audio_tensor.shape[-1]
    n_out = int(n_orig * ratio)
    interp_win, precision, _ = resampy.filters.get_filter("kaiser_best")
    interp_win = torch.from_numpy(interp_win.astype(np.float32))
    interp_delta = torch.diff(interp_win, append=interp_win[-1:])
    num_table = int(precision)
    if ratio < 1.0:
        interp_win = interp_win * ratio
        interp_delta = interp_delta * ratio
    index_step = int(scale * num_table)
    nwin = interp_win.numel()
    t_all = torch.arange(n_out, dtype=torch.float32) / ratio
    out = torch.zeros((audio_tensor.shape[0], n_out), dtype=audio_tensor.dtype)
    max_taps = (nwin + index_step - 1) // index_step
    for begin in range(0, n_out, 4096):
        t = t_all[begin : begin + 4096]
        n = torch.floor(t).long()
        frac = scale * (t - n.to(t.dtype))
        index_frac = frac * num_table
        offset = torch.floor(index_frac).long()
        eta = index_frac - offset.to(index_frac.dtype)
        ii = torch.arange(max_taps).view(1, -1)
        li = offset.view(-1, 1) + ii * index_step
        lmax = torch.minimum(n + 1, (nwin - offset) // index_step).view(-1, 1)
        lm = ii < lmax
        li_safe = li.clamp(0, nwin - 1)
        lw = interp_win[li_safe] + eta.view(-1, 1) * interp_delta[li_safe]
        left_idx = (n.view(-1, 1) - ii).clamp(0, n_orig - 1)
        left = (lw * lm).to(audio_tensor.dtype)
        lv = audio_tensor[:, left_idx]
        frac_r = scale - frac
        index_frac = frac_r * num_table
        offset = torch.floor(index_frac).long()
        eta = index_frac - offset.to(index_frac.dtype)
        ri = offset.view(-1, 1) + ii * index_step
        rmax = torch.minimum(n_orig - n - 1, (nwin - offset) // index_step).view(-1, 1)
        rm = ii < rmax
        ri_safe = ri.clamp(0, nwin - 1)
        rw = interp_win[ri_safe] + eta.view(-1, 1) * interp_delta[ri_safe]
        right_idx = (n.view(-1, 1) + ii + 1).clamp(0, n_orig - 1)
        right = (rw * rm).to(audio_tensor.dtype)
        out[:, begin : begin + t.numel()] = (
            (lv * left.unsqueeze(0)).sum(-1)
            + (audio_tensor[:, right_idx] * right.unsqueeze(0)).sum(-1)
        )
    return out


class TestTTSOptimizations(unittest.TestCase):
    def test_lazy_imports_avoid_heavy_unused_modules(self):
        code = (
            "import os, sys, json; "
            f"os.chdir({str(SOURCE)!r}); "
            f"sys.path[:0] = [{str(SOURCE)!r}, {str(SOURCE / 'GPT_SoVITS')!r}]; "
            "from TTS_infer_pack import TTS as upstream; "
            "banned = ['BigVGAN', 'peft', 'ffmpeg', 'librosa', 'f5_tts', 'tools.audio_sr']; "
            "loaded = [m for m in banned if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
            "print(json.dumps(loaded))"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        loaded = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(loaded, [], f"Heavy modules should be lazily imported, got: {loaded}")

    def test_resample_match_librosa_equivalence(self):
        orig_cwd = os.getcwd()
        os.chdir(SOURCE)
        try:
            from TTS_infer_pack import TTS as upstream
        finally:
            os.chdir(orig_cwd)
        torch.manual_seed(123)
        wav = torch.randn(1, 3200, dtype=torch.float32) * 0.3
        expected = _reference_resampy_gpu_math(wav, 32000, 16000)
        actual = upstream.resample(wav, 32000, 16000, torch.device("cpu"), match_librosa=True)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, wav.dtype)
        max_diff = (actual - expected).abs().max().item()
        self.assertLess(max_diff, 1e-4)
        same = upstream.resample(wav, 16000, 16000, torch.device("cpu"), match_librosa=True)
        self.assertTrue(torch.equal(same, wav))
        self.assertIsNot(same, wav)

    def test_sola_algorithm_exact_and_no_sync_print_and_cached(self):
        orig_cwd = os.getcwd()
        os.chdir(SOURCE)
        try:
            from TTS_infer_pack import TTS as upstream
        finally:
            os.chdir(orig_cwd)
        tts_obj = object.__new__(upstream.TTS)
        torch.manual_seed(42)
        f1 = torch.randn(4096, dtype=torch.float32) * 0.5
        f2 = torch.randn(4096, dtype=torch.float32) * 0.5
        expected = _reference_sola([f1, f2], overlap_len=1280, search_len=320)
        upstream.sola_window_cache.clear()
        upstream.sola_ones_cache.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            actual = tts_obj.sola_algorithm([f1.clone(), f2.clone()], overlap_len=1280, search_len=320)
        self.assertEqual(buf.getvalue(), "")
        self.assertTrue(torch.equal(actual, expected))
        self.assertIn((1280, "cpu", torch.float32), upstream.sola_window_cache)
        self.assertIn((1280, "cpu", torch.float32), upstream.sola_ones_cache)
        cached_win = upstream.sola_window_cache[(1280, "cpu", torch.float32)]
        actual2 = tts_obj.sola_algorithm([f1.clone(), f2.clone()], overlap_len=1280, search_len=320)
        self.assertIs(upstream.sola_window_cache[(1280, "cpu", torch.float32)], cached_win)
        self.assertTrue(torch.equal(actual2, expected))

    def test_audio_postprocess_exact_for_normal_and_clipping_signals(self):
        orig_cwd = os.getcwd()
        os.chdir(SOURCE)
        try:
            from TTS_infer_pack import TTS as upstream
        finally:
            os.chdir(orig_cwd)
        tts_obj = object.__new__(upstream.TTS)
        tts_obj.configs = SimpleNamespace(sampling_rate=32000, device=torch.device("cpu"))
        tts_obj.precision = torch.float32
        for dtype in (torch.float32, torch.float16):
            tts_obj.precision = dtype
            for scale in (0.6, 1.8):
                torch.manual_seed(7)
                frag = (torch.randn(512, dtype=torch.float32) * scale).to(dtype)
                # Reference behavior
                ref = frag.clone()
                m = torch.abs(ref).max()
                if m > 1:
                    ref = ref / m
                ref_np = (ref.cpu().numpy() * 32768).astype(np.int16)
                sr, got_np = tts_obj.audio_postprocess([[frag.clone()]], 32000, None, 1.0, False, 0.0, False)
                self.assertEqual(sr, 32000)
                self.assertEqual(got_np.dtype, np.int16)
                self.assertTrue(np.array_equal(got_np, ref_np))

    def test_v2pro_init_deletes_enc_q(self):
        orig_cwd = os.getcwd()
        os.chdir(SOURCE)
        try:
            from TTS_infer_pack import TTS as upstream
        finally:
            os.chdir(orig_cwd)

        class FakeVits(nn.Module):
            def __init__(self, *a, **kw):
                super().__init__()
                self.enc_q = nn.Linear(4, 4)
                self.dec = nn.Linear(4, 4)

            def load_state_dict(self, sd, strict=False):
                return SimpleNamespace(missing_keys=[], unexpected_keys=[])

        tts_obj = object.__new__(upstream.TTS)
        tts_obj.configs = SimpleNamespace(
            vits_weights_path="fake.pth",
            default_configs={"v2ProPlus": {"vits_weights_path": "fake.pth"}},
            device=torch.device("cpu"),
            is_half=False,
            use_vocoder=False,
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
        self.assertTrue(tts_obj.is_v2pro)
        self.assertFalse(hasattr(tts_obj.vits_model, "enc_q"))


class TestModelsCaching(unittest.TestCase):
    def _make_tiny_text_encoder(self):
        orig_cwd = os.getcwd()
        os.chdir(SOURCE)
        try:
            from module.models import TextEncoder
        finally:
            os.chdir(orig_cwd)
        enc = TextEncoder(
            out_channels=16,
            hidden_channels=192,
            filter_channels=32,
            n_heads=2,
            n_layers=2,
            kernel_size=3,
            p_dropout=0.0,
            version="v2",
        ).eval()
        return enc

    def test_text_encoder_caches_text_branch_bit_exact(self):
        torch.manual_seed(11)
        enc = self._make_tiny_text_encoder()
        y1 = torch.randn(1, 768, 20)
        y2 = torch.randn(1, 768, 28)
        y1_len = torch.LongTensor([20])
        y2_len = torch.LongTensor([28])
        phones = torch.randint(1, 50, (1, 12))
        phones_len = torch.LongTensor([12])
        ge = torch.randn(1, 512, 1)

        orig_encoder_text = enc.encoder_text.forward
        calls = {"n": 0}

        def counted(*a, **kw):
            calls["n"] += 1
            return orig_encoder_text(*a, **kw)

        enc.encoder_text.forward = counted
        with torch.no_grad():
            out1 = enc(y1, y1_len, phones, phones_len, ge)
            out2 = enc(y2, y2_len, phones, phones_len, ge)
            # Identical content in a new tensor on CPU also hits cache
            out2_copy = enc(y2, y2_len, phones.clone(), torch.LongTensor([12]), ge)
        self.assertEqual(calls["n"], 1)
        self.assertTrue(torch.equal(out2[0], out2_copy[0]))
        self.assertTrue(torch.equal(out2[1], out2_copy[1]))

        # Compare against uncached execution (cleared cache)
        enc._text_cache.clear()
        with torch.no_grad():
            ref2 = enc(y2, y2_len, phones, phones_len, ge)
        self.assertEqual(calls["n"], 2)
        for a, b in zip(out2, ref2):
            self.assertTrue(torch.equal(a, b))

        # Different phones invalidates/misses cache
        phones_other = phones.clone()
        phones_other[0, 0] = (phones_other[0, 0] + 1) % 50
        with torch.no_grad():
            _ = enc(y2, y2_len, phones_other, phones_len, ge)
        self.assertEqual(calls["n"], 3)

    def test_synthesizer_trn_caches_ge_and_ge512(self):
        orig_cwd = os.getcwd()
        os.chdir(SOURCE)
        try:
            from module.models import SynthesizerTrn
        finally:
            os.chdir(orig_cwd)
        torch.manual_seed(19)
        model = object.__new__(SynthesizerTrn)
        nn.Module.__init__(model)
        model.version = "v2ProPlus"
        model.is_v2pro = True
        model.semantic_frame_rate = "25hz"
        model._ge_cache = None
        model._len_tensor_cache = {}
        ref_calls = {"ref_enc": 0, "sv_emb": 0}

        class TinyRefEnc(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Conv1d(704, 16, 1)

            def forward(self, x, mask):
                ref_calls["ref_enc"] += 1
                return self.proj(x).mean(dim=-1, keepdim=True)

        class TinySvEmb(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(32, 16)

            def forward(self, x):
                ref_calls["sv_emb"] += 1
                return self.lin(x)

        model.ref_enc = TinyRefEnc()
        model.sv_emb = TinySvEmb()
        model.prelu = nn.PReLU(num_parameters=16)
        model.ge_to512 = nn.Linear(16, 32)
        model.eval()

        refer = [torch.randn(1, 704, 24)]
        sv = [torch.randn(1, 32)]
        with torch.no_grad():
            ge1, ge512_1 = model._resolve_ge(refer, sv)
            ge2, ge512_2 = model._resolve_ge(refer, sv)
        self.assertEqual(ref_calls["ref_enc"], 1)
        self.assertEqual(ref_calls["sv_emb"], 1)
        self.assertIs(ge1, ge2)
        self.assertIs(ge512_1, ge512_2)

        # Compare against fresh computation
        model._ge_cache = None
        with torch.no_grad():
            ge3, ge512_3 = model._resolve_ge(refer, sv)
        self.assertEqual(ref_calls["ref_enc"], 2)
        self.assertTrue(torch.equal(ge1, ge3))
        self.assertTrue(torch.equal(ge512_1, ge512_3))

        # Changed reference recomputes
        refer2 = [torch.randn(1, 704, 24)]
        with torch.no_grad():
            ge4, _ = model._resolve_ge(refer2, sv)
        self.assertEqual(ref_calls["ref_enc"], 3)
        self.assertFalse(torch.equal(ge1, ge4))


class TestTrtSovitsModules(unittest.TestCase):
    def _build_fake_model(self):
        class FakeEncP(nn.Module):
            def __init__(self):
                super().__init__()
                self.out_channels = 8
                self.ssl_proj = nn.Conv1d(16, 16, 1)
                self.proj = nn.Conv1d(16, 16, 1)
                self.fallback_hits = 0

            def forward(self, y, yl, text, tl, ge, speed=1, test=None, result_length=None, overlap_frames=None, padding_length=None):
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
                return self.lin(x) * x_mask

        class FakeDec(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Conv1d(8, 1, 1)
                self.calls = 0

            def forward(self, x, g=None):
                self.calls += 1
                return self.lin(x)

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

    def test_fused_flow_decoder_and_encoder_overlap_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            plans = {}
            for name in ("encoder.plan", "flow_decoder.plan"):
                p = d / name
                p.write_bytes(name.encode("utf-8"))
                plans[name] = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest = {
                "validated": True,
                "identity": {"graphVersion": trt_sovits.GRAPH_VERSION_V2, "flowDecoderMaxFrames": 256},
                "plans": plans,
            }
            (d / "manifest.json").write_text(json.dumps(manifest))

            class FakeEngine:
                def __init__(self, path):
                    self.name = Path(path).stem
                    self.outputs = {}
                    self.calls = 0

                def __call__(self, inputs):
                    self.calls += 1
                    if self.name == "encoder":
                        y = inputs["y"]
                        # Simulate TRT reusing the same buffer on identical shape!
                        if "encoded" not in self.outputs or self.outputs["encoded"].shape != y.shape:
                            self.outputs["encoded"] = torch.empty_like(y)
                            self.outputs["mask"] = torch.ones((1, 1, y.shape[2]), dtype=y.dtype)
                        self.outputs["encoded"].copy_(y * 2.0)
                        return self.outputs
                    if self.name == "flow_decoder":
                        z = inputs["latent"]
                        return {"audio": z[:, :1, :] * inputs["mask"]}
                    raise AssertionError(self.name)

            model = self._build_fake_model()
            with patch.object(trt_sovits, "Engine", FakeEngine), \
                 patch.object(trt_sovits, "identity", side_effect=lambda cfg, graph_version=None: {"graphVersion": graph_version, "flowDecoderMaxFrames": 256}), \
                 patch.object(trt_sovits, "validate_identity", return_value=None):
                mods = trt_sovits.Modules(d, {}, model)

            self.assertTrue(mods.fused_flow_decoder)
            self.assertEqual(len(mods.all_engines()), 2)
            self.assertEqual(mods.flow_decoder_max_frames, 256)

            # Encoder call 1 (no overlap) and call 2 with SAME shape + overlap aliasing prev_buf
            y1 = torch.ones(1, 16, 32)
            y2 = torch.full((1, 16, 32), 3.0)
            text = torch.ones(1, 8, dtype=torch.long)
            ge = torch.zeros(1, 16, 1)
            yl = torch.LongTensor([32])
            tl = torch.LongTensor([8])

            x1, _, _, _, latent1, _ = model.enc_p(y1, yl, text, tl, ge)
            overlap = latent1[:, :, -4:]  # value 2.0, aliases FakeEngine.outputs['encoded']!
            x2, _, _, _, _, _ = model.enc_p(y2, yl, text, tl, ge, result_length=16, overlap_frames=overlap)

            # Verify exact crossfade math (without overlap being corrupted by buffer reuse!)
            w = torch.sin(torch.arange(8) * torch.pi / 8)
            expected_blend = w[:4].view(1, 1, -1) * 6.0 + w[4:].view(1, 1, -1) * 2.0
            self.assertTrue(torch.allclose(x2[:, :, :4], expected_blend, atol=1e-6))
            self.assertIn((4, torch.device("cpu")), mods._window_cache)

            # FlowDecoder TRT path (<= 256 frames)
            z_small = torch.randn(1, 8, 64)
            mask_small = torch.ones(1, 1, 64)
            out_trt = model._flow_and_decode(z_small, mask_small, ge)
            self.assertEqual(mods.engines["flow_decoder"].calls, 1)
            self.assertEqual(model.flow.calls, 0)
            self.assertTrue(torch.equal(out_trt, z_small[:, :1, :]))

            # FlowDecoder PyTorch fallback (> 256 frames)
            z_big = torch.randn(1, 8, 300)
            mask_big = torch.ones(1, 1, 300)
            out_fb = model._flow_and_decode(z_big, mask_big, ge)
            self.assertEqual(mods.fallback_calls, 1)
            self.assertEqual(model.flow.calls, 1)
            self.assertEqual(model.dec.calls, 1)
            self.assertEqual(out_fb.shape, (1, 1, 300))


class TestWorkerLifecycleAndSharing(unittest.TestCase):
    def test_share_trt_device_memory_combines_gpt_and_sovits_engines(self):
        e1, e2, e3, e4 = object(), object(), object(), object()
        trt_gpt = SimpleNamespace(all_engines=lambda: [e1, e2])
        trt_voice = SimpleNamespace(all_engines=lambda: [e3, e4])
        recorded = []

        class FakeEngineCls:
            @classmethod
            def share_device_memory(cls, engines):
                recorded.extend(engines)

        n = worker.share_trt_device_memory(trt_gpt, trt_voice, engine_cls=FakeEngineCls)
        self.assertEqual(n, 4)
        self.assertEqual(recorded, [e1, e2, e3, e4])

        # Safe no-op when share_device_memory does not exist
        class LegacyEngineCls:
            pass

        self.assertEqual(worker.share_trt_device_memory(trt_gpt, trt_voice, engine_cls=LegacyEngineCls), 0)

    def test_offload_trt_replaced_weights_keeps_enc_p_proj_and_wraps_fallback(self):
        class FakeEncP(nn.Module):
            def __init__(self):
                super().__init__()
                self.ssl_proj = nn.Linear(4, 4)
                self.encoder2 = nn.Linear(4, 4)
                self.proj = nn.Linear(4, 8)

        class FakeFallback(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Linear(4, 4)
                self.calls = 0

            def process_prompt(self, x, *a, **kw):
                self.calls += 1
                return self.w(x)

            def decode_next_token(self, x, *a, **kw):
                self.calls += 1
                return self.w(x)

        tts = SimpleNamespace(
            t2s_model=SimpleNamespace(model=SimpleNamespace(h=nn.Linear(4, 4))),
            vits_model=SimpleNamespace(enc_p=FakeEncP(), flow=nn.Linear(4, 4), dec=nn.Linear(4, 4)),
        )
        trt_gpt = SimpleNamespace(fallback=FakeFallback())
        trt_voice = SimpleNamespace()
        moved = worker.offload_trt_replaced_weights(tts, trt_gpt, trt_voice)
        self.assertIn("t2s.h", moved)
        self.assertIn("vits.enc_p.ssl_proj", moved)
        self.assertIn("vits.enc_p.encoder2", moved)
        self.assertNotIn("vits.enc_p.proj", moved)
        self.assertIn("vits.flow", moved)
        self.assertIn("vits.dec", moved)
        # Fallback wrapper works seamlessly
        out = trt_gpt.fallback.process_prompt(torch.randn(1, 4))
        self.assertEqual(out.shape, (1, 4))

    def test_reference_model_lifecycle_offload_and_restore_on_change(self):
        class TrackedModule(nn.Module):
            def __init__(self, initial_dev="cuda:0"):
                super().__init__()
                self.p = nn.Parameter(torch.zeros(2))
                self.moves = []
                self.fake_dev = initial_dev

            def to(self, device, *args, **kwargs):
                self.moves.append(str(device))
                self.fake_dev = str(device)
                return self

        tts = SimpleNamespace(
            prompt_cache={"ref_audio_path": "ref_a.wav"},
            cnhuhbert_model=TrackedModule(),
            sv_model=SimpleNamespace(embedding_model=TrackedModule()),
            vits_model=SimpleNamespace(
                ssl_proj=TrackedModule(),
                ref_enc=TrackedModule(),
                sv_emb=TrackedModule(),
                ge_to512=TrackedModule(),
                prelu=TrackedModule(),
            ),
        )
        flushes = {"n": 0}
        lc = worker.ReferenceModelLifecycle(tts, device="cuda", cache_speaker=True, empty_cache_fn=lambda: flushes.__setitem__("n", flushes["n"] + 1))

        with patch.object(worker, "_module_is_on_device", side_effect=lambda m, d: m.fake_dev.startswith(str(d))):
            moved1 = lc.offload_prompt_extractors()
            self.assertEqual(set(moved1), {"cnhuhbert", "vits.ssl_proj"})
            self.assertEqual(flushes["n"], 1)

            moved2 = lc.offload_after_request(speaker_cache_ready=True, ge_cache_ready=True)
            self.assertEqual(set(moved2), {"sv.embedding_model", "vits.ref_enc", "vits.sv_emb", "vits.ge_to512", "vits.prelu"})
            self.assertEqual(flushes["n"], 2)

            # Same ref audio -> no restore, no extra empty_cache
            self.assertEqual(lc.before_request("ref_a.wav"), [])
            self.assertEqual(lc.offload_after_request(speaker_cache_ready=True, ge_cache_ready=True), [])
            self.assertEqual(flushes["n"], 2)

            # Ref audio changes -> restores all offloaded models back to cuda
            restored = lc.before_request("ref_b.wav")
            self.assertEqual(
                set(restored),
                {"cnhuhbert", "vits.ssl_proj", "sv.embedding_model", "vits.ref_enc", "vits.sv_emb", "vits.ge_to512", "vits.prelu"},
            )
            self.assertEqual(tts.cnhuhbert_model.fake_dev, "cuda")
            self.assertEqual(tts.sv_model.embedding_model.fake_dev, "cuda")
            self.assertEqual(tts.vits_model.sv_emb.fake_dev, "cuda")


class TestReferenceCacheOptionalFields(unittest.TestCase):
    def test_optional_fields_roundtrip_and_unknown_rejected(self):
        class VoiceWithOpt:
            def __init__(self, include_opt=False):
                self.calls = 0
                self.include_opt = include_opt
                self.prompt_cache = {}

            def set_ref_audio(self, path):
                self.calls += 1
                self.prompt_cache.update(
                    prompt_semantic=torch.arange(4),
                    refer_spec=[(torch.ones(2, 3), torch.zeros(1, 4))],
                    raw_audio=torch.zeros(1, 4),
                    raw_sr=32000,
                    ref_audio_path=path,
                )
                if self.include_opt:
                    self.prompt_cache["sv_emb"] = [torch.ones(1, 8)]
                    self.prompt_cache["ge"] = torch.full((1, 4, 1), 0.5)

        with tempfile.TemporaryDirectory() as td:
            entry = Path(td) / "opt-entry"
            v1 = VoiceWithOpt(include_opt=True)
            c1 = reference_cache.ReferenceFeatures(v1, entry, "cpu", lambda a: {"audio": "x"})
            v1.set_ref_audio("a.wav")
            self.assertEqual(c1.stats["status"], "built")

            v2 = VoiceWithOpt(include_opt=False)
            c2 = reference_cache.ReferenceFeatures(v2, entry, "cpu", lambda a: {"audio": "x"})
            v2.set_ref_audio("a.wav")
            self.assertEqual(c2.stats["status"], "hit")
            self.assertEqual(v2.calls, 0)
            self.assertTrue(torch.equal(v2.prompt_cache["ge"], v1.prompt_cache["ge"]))
            self.assertTrue(reference_cache.equal(v2.prompt_cache["sv_emb"], v1.prompt_cache["sv_emb"]))

            # Injecting an unknown key into features.pt must still be rejected
            pt_path = entry / "features.pt"
            payload = torch.load(pt_path, map_location="cpu", weights_only=True)
            payload["unexpected_key"] = torch.zeros(1)
            torch.save(payload, pt_path)
            manifest_path = entry / "manifest.json"
            m = json.loads(manifest_path.read_text(encoding="utf8"))
            m["featuresSha256"] = reference_cache.sha(pt_path)
            manifest_path.write_text(json.dumps(m), encoding="utf8")

            v3 = VoiceWithOpt(include_opt=False)
            c3 = reference_cache.ReferenceFeatures(v3, entry, "cpu", lambda a: {"audio": "x"})
            v3.set_ref_audio("a.wav")
            self.assertEqual(c3.stats["status"], "rejected")
            self.assertEqual(v3.calls, 1)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    assert not torch.cuda.is_initialized(), "CPU tests must never initialize CUDA!"
    sys.exit(not result.result.wasSuccessful())
