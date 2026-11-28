"""Pure-CPU unit tests for lossless VRAM compression in GPT TRT (dual-profile FP16) & SoVITS (160-frame cap)."""
import hashlib
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".sovitskit" / "runtimes" / "gpt-sovits" / "source"
if not UPSTREAM.is_dir():
    raise unittest.SkipTest("Prepared local GPT-SoVITS runtime source not found under .sovitskit/runtimes/gpt-sovits/source")
sys.path[:0] = [str(ROOT / "python"), str(UPSTREAM), str(UPSTREAM / "GPT_SoVITS")]

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise unittest.SkipTest(f"Optional TRT/ONNX test dependency missing: {exc}")

import minimal_t2s
import trt_ar
import trt_sovits


def _make_small_config(n_layer=3, hidden_dim=64, head=4, vocab_size=65):
    return {
        "model": {
            "hidden_dim": hidden_dim,
            "embedding_dim": hidden_dim,
            "head": head,
            "n_layer": n_layer,
            "vocab_size": vocab_size,
            "phoneme_vocab_size": 32,
            "dropout": 0.0,
            "EOS": vocab_size - 1,
        }
    }


def _make_gpt_sovits_prompt_mask(x_len, y_len):
    """Build real GPT-SoVITS bidirectional-text + causal-audio prefill mask."""
    x_mask = torch.nn.functional.pad(torch.zeros((x_len, x_len), dtype=torch.bool), (0, y_len), value=True)
    y_mask = torch.nn.functional.pad(torch.triu(torch.ones((y_len, y_len), dtype=torch.bool), diagonal=1), (x_len, 0), value=False)
    return torch.cat([x_mask, y_mask], dim=0)


class TestUnifiedTransformerMathAndOnnx(unittest.TestCase):
    def test_forward_unified_matches_original_prefill_and_step(self):
        cfg = _make_small_config(n_layer=3, hidden_dim=64, head=4, vocab_size=65)
        torch.manual_seed(2026)
        model = minimal_t2s.Text2SemanticDecoder(cfg).eval()
        tr = model.t2s_transformer

        with torch.no_grad():
            # Profile 1 (Prefill): q_len=T, kv_len=1 with both zero and non-zero stale dummy slots.
            for x_len, y_len in [(10, 6), (20, 17), (32, 32)]:
                t_len = x_len + y_len
                px = torch.randn((1, t_len, 64))
                pm = _make_gpt_sovits_prompt_mask(x_len, y_len)
                h_ref, ks_ref, vs_ref = tr.process_prompt(px, pm)
                k_ref_stack = torch.stack(ks_ref)
                v_ref_stack = torch.stack(vs_ref)

                prefill_mask = torch.ones((1, 1, t_len, t_len + 1), dtype=torch.bool)
                prefill_mask[0, 0, :, 1:] = pm

                for stale_scale in (0.0, 7.5):
                    dummy_k = torch.randn((3, 1, 1, 64)) * stale_scale
                    dummy_v = torch.randn((3, 1, 1, 64)) * stale_scale
                    h_uni, k_uni, v_uni = tr.forward_unified(px, dummy_k, dummy_v, prefill_mask)
                    self.assertEqual(h_uni.shape, (1, t_len, 64))
                    self.assertEqual(k_uni.shape, (3, 1, t_len, 64))
                    self.assertEqual(v_uni.shape, (3, 1, t_len, 64))
                    self.assertLess((h_uni - h_ref).abs().max().item(), 1e-5)
                    self.assertLess((k_uni - k_ref_stack).abs().max().item(), 1e-5)
                    self.assertLess((v_uni - v_ref_stack).abs().max().item(), 1e-5)

            # Direct 4-argument T2SBlock.forward_unified call equivalence
            t_len = 16
            px = torch.randn((1, t_len, 64))
            pm = _make_gpt_sovits_prompt_mask(8, 8)
            h_blk_ref, k_blk_ref, v_blk_ref = tr.blocks[0].process_prompt(px, pm)
            prefill_mask = torch.ones((1, 1, t_len, t_len + 1), dtype=torch.bool)
            prefill_mask[0, 0, :, 1:] = pm
            bias = torch.where(prefill_mask, px.new_full((), -1e4), px.new_zeros(()))
            h_blk_uni, k_blk_uni, v_blk_uni = tr.blocks[0].forward_unified(
                px, torch.randn((1, 1, 64)), torch.randn((1, 1, 64)), bias
            )
            self.assertLess((h_blk_uni - h_blk_ref).abs().max().item(), 1e-5)
            self.assertLess((k_blk_uni - k_blk_ref).abs().max().item(), 1e-5)
            self.assertLess((v_blk_uni - v_blk_ref).abs().max().item(), 1e-5)

            # Profile 0 (Step): q_len=1, kv_len=512 across multi-step decode vs original decode_next_token & inplace_kv
            max_len = 512
            init_len = 24
            px = torch.randn((1, init_len, 64))
            pm = _make_gpt_sovits_prompt_mask(12, 12)
            _, ks_ref, vs_ref = tr.process_prompt(px, pm)
            k_cache = torch.zeros((3, 1, max_len, 64))
            v_cache = torch.zeros((3, 1, max_len, 64))
            k_cache[:, :, :init_len, :] = torch.stack(ks_ref)
            v_cache[:, :, :init_len, :] = torch.stack(vs_ref)

            step_mask_513 = torch.ones((1, 1, 1, max_len + 1), dtype=torch.bool)
            step_mask_513[:, :, :, :init_len] = False
            step_mask_513[:, :, :, max_len] = False

            for step_i in range(8):
                sx = torch.randn((1, 1, 64))
                h_uni, k_new, v_new = tr.forward_unified(sx, k_cache, v_cache, step_mask_513)
                h_cat, ks_ref, vs_ref = tr.decode_next_token(sx, ks_ref, vs_ref)

                self.assertEqual(k_new.shape, (3, 1, 1, 64))
                self.assertEqual(v_new.shape, (3, 1, 1, 64))
                self.assertLess((h_uni - h_cat).abs().max().item(), 1e-5)
                self.assertLess((k_new - torch.stack([t[:, -1:, :] for t in ks_ref])).abs().max().item(), 1e-5)
                self.assertLess((v_new - torch.stack([t[:, -1:, :] for t in vs_ref])).abs().max().item(), 1e-5)

                pos = init_len + step_i
                k_cache[:, :, pos:pos + 1, :] = k_new
                v_cache[:, :, pos:pos + 1, :] = v_new
                step_mask_513[0, 0, 0, pos] = False

            # Edge case: all 512 past slots masked (only current token visible) -> finite and matches single-token attention
            all_past_masked = torch.ones((1, 1, 1, max_len + 1), dtype=torch.bool)
            all_past_masked[0, 0, 0, max_len] = False
            h0, k0, v0 = tr.forward_unified(
                torch.randn((1, 1, 64)), torch.zeros((3, 1, max_len, 64)), torch.zeros((3, 1, max_len, 64)), all_past_masked
            )
            self.assertTrue(torch.isfinite(h0).all())
            self.assertEqual(k0.shape, (3, 1, 1, 64))
            self.assertEqual(v0.shape, (3, 1, 1, 64))

    def test_single_transformer_onnx_export_checker_dynamic_axes_and_ort_dual_profile(self):
        cfg = _make_small_config(n_layer=3, hidden_dim=64, head=4, vocab_size=65)
        torch.manual_seed(777)
        model = minimal_t2s.Text2SemanticDecoder(cfg).eval()

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "transformer.onnx"
            trt_ar.export_unified_transformer_onnx(model, onnx_path, device="cpu", dtype=torch.float32)
            onnx.checker.check_model(str(onnx_path))

            loaded = onnx.load(str(onnx_path))
            self.assertEqual([i.name for i in loaded.graph.input], ["x", "k_cache", "v_cache", "attn_mask"])
            self.assertEqual([o.name for o in loaded.graph.output], ["hidden", "k_new", "v_new"])

            def dim_params(val_info):
                return [d.dim_param or d.dim_value for d in val_info.type.tensor_type.shape.dim]

            inputs_by_name = {i.name: dim_params(i) for i in loaded.graph.input}
            outputs_by_name = {o.name: dim_params(o) for o in loaded.graph.output}
            self.assertEqual(inputs_by_name["x"], [1, "q_len", 64])
            self.assertEqual(inputs_by_name["k_cache"], [3, 1, "kv_len", 64])
            self.assertEqual(inputs_by_name["v_cache"], [3, 1, "kv_len", 64])
            self.assertEqual(inputs_by_name["attn_mask"], [1, 1, "q_len", "total_len"])
            self.assertEqual(outputs_by_name["hidden"][1:], ["q_len", 64])
            self.assertEqual(outputs_by_name["k_new"][2:], ["q_len", 64])
            self.assertEqual(outputs_by_name["v_new"][2:], ["q_len", 64])
            self.assertEqual(outputs_by_name["k_new"][0], 3)
            self.assertEqual(outputs_by_name["v_new"][0], 3)

            op_types = [n.op_type for n in loaded.graph.node]
            self.assertNotIn("ScatterElements", op_types)
            self.assertNotIn("ScatterND", op_types)
            self.assertNotIn("Range", op_types)
            # attn_bias Where must be computed ONCE outside the layer loop.
            self.assertEqual(op_types.count("Where"), 1)

            # Execute the single exported ONNX on CPU ORT for BOTH Profile 0 (step) and Profile 1 (prefill)!
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

            with torch.no_grad():
                # Profile 1 (Prefill) with two distinct dynamic lengths T=16 and T=41
                for t_len in (16, 41):
                    px = torch.randn((1, t_len, 64), dtype=torch.float32)
                    pm = _make_gpt_sovits_prompt_mask(t_len // 2, t_len - t_len // 2)
                    prefill_mask = torch.ones((1, 1, t_len, t_len + 1), dtype=torch.bool)
                    prefill_mask[0, 0, :, 1:] = pm
                    dummy_k = torch.randn((3, 1, 1, 64), dtype=torch.float32)
                    dummy_v = torch.randn((3, 1, 1, 64), dtype=torch.float32)

                    ort_h, ort_k, ort_v = sess.run(
                        None,
                        {
                            "x": px.numpy(),
                            "k_cache": dummy_k.numpy(),
                            "v_cache": dummy_v.numpy(),
                            "attn_mask": prefill_mask.numpy(),
                        },
                    )
                    ref_h, ref_ks, ref_vs = model.t2s_transformer.process_prompt(px, pm)
                    self.assertLess(np.max(np.abs(ort_h - ref_h.numpy())), 1e-5)
                    self.assertLess(np.max(np.abs(ort_k - torch.stack(ref_ks).numpy())), 1e-5)
                    self.assertLess(np.max(np.abs(ort_v - torch.stack(ref_vs).numpy())), 1e-5)

                # Profile 0 (Step): q_len=1, kv_len=512
                max_len = 512
                init_len = 20
                px = torch.randn((1, init_len, 64), dtype=torch.float32)
                pm = _make_gpt_sovits_prompt_mask(10, 10)
                _, ks_ref, vs_ref = model.t2s_transformer.process_prompt(px, pm)
                k_pad = torch.zeros((3, 1, max_len, 64), dtype=torch.float32)
                v_pad = torch.zeros((3, 1, max_len, 64), dtype=torch.float32)
                k_pad[:, :, :init_len, :] = torch.stack(ks_ref)
                v_pad[:, :, :init_len, :] = torch.stack(vs_ref)
                step_mask = torch.ones((1, 1, 1, max_len + 1), dtype=torch.bool)
                step_mask[:, :, :, :init_len] = False
                step_mask[:, :, :, max_len] = False

                sx = torch.randn((1, 1, 64), dtype=torch.float32)
                ort_h, ort_k, ort_v = sess.run(
                    None,
                    {
                        "x": sx.numpy(),
                        "k_cache": k_pad.numpy(),
                        "v_cache": v_pad.numpy(),
                        "attn_mask": step_mask.numpy(),
                    },
                )
                ref_h, ref_ks, ref_vs = model.t2s_transformer.decode_next_token(sx, ks_ref, vs_ref)
                self.assertLess(np.max(np.abs(ort_h - ref_h.numpy())), 1e-5)
                self.assertLess(np.max(np.abs(ort_k - torch.stack([t[:, -1:, :] for t in ref_ks]).numpy())), 1e-5)
                self.assertLess(np.max(np.abs(ort_v - torch.stack([t[:, -1:, :] for t in ref_vs]).numpy())), 1e-5)


class TestDualProfileEngineAndTransformerRuntime(unittest.TestCase):
    def test_prepare_source_is_pure_fp16_dual_profile(self):
        self.assertEqual(trt_ar.GRAPH_VERSION, "unified-dual-profile-transformer-v3")
        src = inspect.getsource(trt_ar.prepare)
        self.assertIn("BuilderFlag.FP16", src)
        self.assertNotIn("BuilderFlag.INT8", src)
        self.assertNotIn("BuilderFlag.FP8", src)
        self.assertIn("builder_optimization_level = 5", src)
        self.assertIn("transformer.plan", src)
        self.assertEqual(src.count("add_optimization_profile"), 2)

    def test_engine_dual_profile_share_memory_and_profile_selection(self):
        class FakeContext:
            def __init__(self):
                self.active_optimization_profile = 0
                self.profile_calls = []
                self.bound_ptr = None
                self.bound_size = None

            def set_device_memory(self, ptr, size):
                self.bound_ptr = ptr
                self.bound_size = size

            def set_optimization_profile_async(self, profile_index, stream_handle):
                self.profile_calls.append((profile_index, stream_handle))
                self.active_optimization_profile = profile_index
                return True

        class FakeTrtEngine:
            def __init__(self, mem_size, num_profiles=2):
                self.device_memory_size_v2 = mem_size
                self.num_optimization_profiles = num_profiles
                self.without_mem_calls = 0

            def create_execution_context_without_device_memory(self):
                self.without_mem_calls += 1
                return FakeContext()

        shared_trt = FakeTrtEngine(8192, num_profiles=2)
        other_trt = FakeTrtEngine(16384, num_profiles=1)

        step_eng = object.__new__(trt_ar.Engine)
        step_eng.log = None
        step_eng.runtime = None
        step_eng.engine = shared_trt
        step_eng.profile_index = 0
        step_eng.context = None
        step_eng._shared_device_memory = None
        step_eng.outputs = {}
        step_eng.calls = 0

        prefill_eng = step_eng.fork(profile_index=1, allocate_device_memory=False)
        self.assertIs(prefill_eng.engine, step_eng.engine)
        self.assertEqual(prefill_eng.profile_index, 1)

        sovits_eng = object.__new__(trt_ar.Engine)
        sovits_eng.log = None
        sovits_eng.runtime = None
        sovits_eng.engine = other_trt
        sovits_eng.profile_index = 0
        sovits_eng.context = None
        sovits_eng._shared_device_memory = None
        sovits_eng.outputs = {}
        sovits_eng.calls = 0

        shared_buf = trt_ar.Engine.share_device_memory([step_eng, prefill_eng, sovits_eng], device="cpu")
        self.assertIsNotNone(shared_buf)
        self.assertEqual(shared_buf.numel(), 16384)
        self.assertEqual(shared_trt.without_mem_calls, 2)
        self.assertEqual(step_eng.context.active_optimization_profile, 0)
        self.assertEqual(prefill_eng.context.active_optimization_profile, 1)
        self.assertEqual(prefill_eng.context.profile_calls, [(1, 0)])
        self.assertEqual(step_eng.context.bound_ptr, shared_buf.data_ptr())
        self.assertEqual(prefill_eng.context.bound_ptr, shared_buf.data_ptr())
        self.assertEqual(sovits_eng.context.bound_ptr, shared_buf.data_ptr())

    def test_unified_transformer_prefill_releases_outputs_and_matches_pytorch(self):
        cfg = _make_small_config(n_layer=2, hidden_dim=64, head=4, vocab_size=65)
        torch.manual_seed(99)
        min_model = minimal_t2s.Text2SemanticDecoder(cfg).eval()
        max_len = 40
        n_layers = 2
        dim = 64

        class MockContext:
            def __init__(self, tensors):
                self._tensors = tensors

            def get_tensor_address(self, name):
                return self._tensors[name].data_ptr()

            def get_tensor_shape(self, name):
                return tuple(self._tensors[name].shape)

        class MockUnifiedEngine:
            def __init__(self, profile_index):
                self.profile_index = profile_index
                self.calls = 0
                self.outputs = {}
                self.context = None
                self.last_inputs_shapes = None

            def __call__(self, inputs, outputs=None):
                self.last_inputs_shapes = {k: tuple(v.shape) for k, v in inputs.items()}
                h, k_new, v_new = min_model.t2s_transformer.forward_unified(
                    inputs["x"], inputs["k_cache"], inputs["v_cache"], inputs["attn_mask"]
                )
                self.outputs["hidden"] = h
                self.outputs["k_new"] = k_new
                self.outputs["v_new"] = v_new
                self.context = MockContext({**inputs, **self.outputs})
                self.calls += 1
                return self.outputs

        tr = object.__new__(trt_ar.Transformer)
        tr.unified = True
        tr.step = MockUnifiedEngine(profile_index=0)
        tr.prefill = MockUnifiedEngine(profile_index=1)
        tr.fallback = min_model.t2s_transformer
        tr.fallback_calls = 0
        tr.active = False
        tr.k_cache = torch.zeros((n_layers, 1, max_len, dim), dtype=torch.float32)
        tr.v_cache = torch.zeros((n_layers, 1, max_len, dim), dtype=torch.float32)
        tr.k_views = [tr.k_cache[i] for i in range(n_layers)]
        tr.v_views = [tr.v_cache[i] for i in range(n_layers)]
        tr.step_x = torch.empty((1, 1, dim), dtype=torch.float32)
        tr.step_idx = torch.zeros((1,), dtype=torch.int64)
        tr.step_mask = torch.ones((1, 1, 1, max_len + 1), dtype=torch.bool)
        tr.step_mask[:, :, :, max_len:].fill_(False)
        tr.false_mask = torch.zeros((1, 1, 1, 1), dtype=torch.bool)
        tr.true_mask = torch.ones((1, 1, 1, 1), dtype=torch.bool)
        tr.mask_positions = torch.arange(max_len, dtype=torch.int64).view(1, 1, 1, max_len)
        tr.graph = None
        tr.graphs = None
        tr.graph_contexts = [tr.step]
        tr.graph_hidden = None
        tr.graph_error = None
        tr.graph_setup_ms = 0.0
        tr.graph_attempted = True
        tr.graph_replays = 0
        tr.capture_enabled = False
        tr.length = 0

        self.assertEqual(tr.all_engines(), [tr.prefill, tr.step])

        with torch.no_grad():
            # Run TWO consecutive prompts so prompt 2 exercises non-zero stale k_cache[:, :, :1, :]!
            for prompt_idx, n in enumerate((18, 22)):
                px = torch.randn((1, n, dim))
                pm = _make_gpt_sovits_prompt_mask(n // 2, n - n // 2)
                h_tr, k_tr, v_tr = tr.process_prompt(px, pm)
                h_ref, k_ref, v_ref = min_model.t2s_transformer.process_prompt(px, pm)

                self.assertLess((h_tr - h_ref).abs().max().item(), 1e-5, f"Prompt {prompt_idx} hidden mismatch")
                # Prefill must use dummy kv_len=1 and immediately clear transient prefill outputs!
                self.assertEqual(tr.prefill.last_inputs_shapes["k_cache"], (n_layers, 1, 1, dim))
                self.assertEqual(tr.prefill.last_inputs_shapes["attn_mask"], (1, 1, n, n + 1))
                self.assertEqual(tr.prefill.outputs, {})
                self.assertEqual(tr.length, n)
                self.assertFalse(bool(tr.step_mask[0, 0, 0, n - 1].item()))
                self.assertTrue(bool(tr.step_mask[0, 0, 0, n].item()))
                self.assertFalse(bool(tr.step_mask[0, 0, 0, max_len].item()))

                for step_i in range(5):
                    sx = torch.randn((1, 1, dim))
                    h_tr, k_tr, v_tr = tr.decode_next_token(sx, k_tr, v_tr)
                    h_ref, k_ref, v_ref = min_model.t2s_transformer.decode_next_token(sx, k_ref, v_ref)
                    self.assertLess((h_tr - h_ref).abs().max().item(), 1e-5)
                    self.assertEqual(tr.step.last_inputs_shapes["k_cache"], (n_layers, 1, max_len, dim))
                    self.assertEqual(tr.step.last_inputs_shapes["attn_mask"], (1, 1, 1, max_len + 1))
                    for layer_i in range(n_layers):
                        self.assertLess((k_tr[layer_i][:, : tr.length] - k_ref[layer_i]).abs().max().item(), 1e-5)
                        self.assertLess((v_tr[layer_i][:, : tr.length] - v_ref[layer_i]).abs().max().item(), 1e-5)

        state = tr.binding_state()
        self.assertEqual(len(state), 1)
        self.assertEqual(state[0]["buffers"]["attn_mask"]["shape"], [1, 1, 1, max_len + 1])


class TestSovitsMaxFrames160AndOutputRelease(unittest.TestCase):
    def test_flow_decoder_max_frames_is_160_and_pure_fp16(self):
        self.assertEqual(trt_sovits.FLOW_DECODER_MAX_FRAMES, 160)
        src = inspect.getsource(trt_sovits.prepare)
        self.assertIn("BuilderFlag.FP16", src)
        self.assertNotIn("BuilderFlag.INT8", src)
        self.assertNotIn("BuilderFlag.FP8", src)

    def test_modules_160_boundary_fallback_and_clears_output_buffers(self):
        class FakeEncP(nn.Module):
            def __init__(self):
                super().__init__()
                self.out_channels = 4
                self.proj = nn.Conv1d(8, 8, 1)

            def forward(self, y, yl, text, tl, ge, speed=1, test=None, result_length=None, overlap_frames=None, padding_length=None):
                mask = torch.ones((y.shape[0], 1, y.shape[2]), dtype=y.dtype)
                stats = self.proj(y) * mask
                m, logs = torch.split(stats, self.out_channels, dim=1)
                return y, m, logs, mask, y, mask

        class FakeFlow(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x, x_mask, g=None, reverse=False):
                self.calls += 1
                return x * x_mask * 2.0

        class FakeDec(nn.Module):
            def __init__(self):
                super().__init__()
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

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            plans = {}
            for name in ("encoder.plan", "flow_decoder.plan"):
                p = d / name
                p.write_bytes(name.encode("utf-8"))
                plans[name] = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest = {
                "validated": True,
                "identity": {"graphVersion": trt_sovits.GRAPH_VERSION_V2, "flowDecoderMaxFrames": 160},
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
                        self.outputs["encoded"] = y.clone()
                        self.outputs["mask"] = torch.ones((1, 1, y.shape[2]), dtype=y.dtype)
                        return self.outputs
                    if self.name == "flow_decoder":
                        z = inputs["latent"]
                        self.outputs["audio"] = z[:, :1, :] * inputs["mask"] * 2.0
                        return self.outputs
                    raise AssertionError(self.name)

            model = FakeModel().eval()
            with patch.object(trt_sovits, "Engine", FakeEngine), \
                 patch.object(trt_sovits, "identity", return_value=manifest["identity"]), \
                 patch.object(trt_sovits, "validate_identity", return_value=None):
                mods = trt_sovits.Modules(d, {}, model)

            self.assertEqual(mods.flow_decoder_max_frames, 160)
            ge = torch.zeros(1, 8, 1)

            # Encoder call clears engine.outputs after returning
            y = torch.randn(1, 8, 32)
            _ = model.enc_p(y, torch.LongTensor([32]), torch.ones(1, 6, dtype=torch.long), torch.LongTensor([6]), ge)
            self.assertEqual(mods.engines["encoder"].outputs, {})

            # 160 frames -> uses TRT flow_decoder, clears engine.outputs after returning
            z160 = torch.randn(1, 4, 160)
            m160 = torch.ones(1, 1, 160)
            out160 = model._flow_and_decode(z160, m160, ge)
            self.assertEqual(mods.engines["flow_decoder"].calls, 1)
            self.assertEqual(mods.engines["flow_decoder"].outputs, {})
            self.assertEqual(model.flow.calls, 0)
            self.assertTrue(torch.equal(out160, z160[:, :1, :] * 2.0))

            # 161 frames -> lossless PyTorch fallback
            z161 = torch.randn(1, 4, 161)
            m161 = torch.ones(1, 1, 161)
            out161 = model._flow_and_decode(z161, m161, ge)
            self.assertEqual(mods.engines["flow_decoder"].calls, 1)
            self.assertEqual(mods.fallback_calls, 1)
            self.assertEqual(model.flow.calls, 1)
            self.assertEqual(model.dec.calls, 1)
            self.assertTrue(torch.equal(out161, z161[:, :1, :] * 2.0))


if __name__ == "__main__":
    result = unittest.main(exit=False)
    assert not torch.cuda.is_initialized(), "CPU tests must never initialize CUDA!"
    sys.exit(not result.result.wasSuccessful())
