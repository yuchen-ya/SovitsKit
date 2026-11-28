"""Pure-CPU unit tests for GPT AR P0+P1 optimizations (no GPU/CUDA/TensorRT runtime)."""
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".sovitskit" / "runtimes" / "gpt-sovits" / "source"
if not UPSTREAM.is_dir():
    raise unittest.SkipTest("Prepared local GPT-SoVITS runtime source not found under .sovitskit/runtimes/gpt-sovits/source")
sys.path[:0] = [str(ROOT / "python"), str(UPSTREAM), str(UPSTREAM / "GPT_SoVITS")]

import torch
import torch.nn.functional as F

import minimal_t2s
import trt_ar
from trt_contract import CacheCompatibilityError
from GPT_SoVITS.AR.models import t2s_model, utils as ar_utils


def _ref_logits_to_probs(
    logits,
    previous_tokens=None,
    temperature=1.0,
    top_k=None,
    top_p=None,
    repetition_penalty=1.0,
):
    if previous_tokens is not None and repetition_penalty != 1.0:
        previous_tokens = previous_tokens.long()
        score = torch.gather(logits, dim=1, index=previous_tokens)
        score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
        logits.scatter_(dim=1, index=previous_tokens, src=score)

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cum_probs > top_p
        sorted_indices_to_remove[:, 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, -float("Inf"))

    logits = logits / max(temperature, 1e-5)

    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        pivot = v[:, -1].unsqueeze(-1)
        logits = torch.where(logits < pivot, -float("Inf"), logits)

    return F.softmax(logits, dim=-1)


def _ref_sample(logits, previous_tokens=None, **sampling_kwargs):
    probs = _ref_logits_to_probs(logits=logits, previous_tokens=previous_tokens, **sampling_kwargs)
    q = torch.empty_like(probs).exponential_(1)
    idx_next = torch.argmax(probs / q, dim=-1, keepdim=True).to(dtype=torch.int)
    return idx_next, probs


def _ref_infer_panel_naive(
    model,
    x,
    x_lens,
    prompts,
    bert_feature,
    top_k=-100,
    top_p=100,
    early_stop_num=-1,
    temperature=1.0,
    repetition_penalty=1.35,
    streaming_mode=False,
    chunk_length=24,
    **kwargs,
):
    mute_emb_sim_matrix = kwargs.get("mute_emb_sim_matrix", None)
    chunk_split_thershold = kwargs.get("chunk_split_thershold", 0.3)
    check_token_num = 2

    x = model.ar_text_embedding(x)
    x = x + model.bert_proj(bert_feature.transpose(1, 2))
    x = model.ar_text_position(x)

    y = prompts
    x_len = x.shape[1]
    x_attn_mask = torch.zeros((x_len, x_len), dtype=torch.bool)
    stop = False
    k_cache = None
    v_cache = None

    if y is not None:
        y_emb = model.ar_audio_embedding(y)
        y_len = y_emb.shape[1]
        prefix_len = y.shape[1]
        y_pos = model.ar_audio_position(y_emb)
        xy_pos = torch.concat([x, y_pos], dim=1)
        ref_free = False
    else:
        y_len = 0
        prefix_len = 0
        xy_pos = x
        y = torch.zeros(x.shape[0], 0, dtype=torch.int, device=x.device)
        ref_free = True

    bsz = x.shape[0]
    src_len = x_len + y_len
    x_attn_mask_pad = F.pad(x_attn_mask, (0, y_len), value=True)
    y_attn_mask = F.pad(
        torch.triu(torch.ones(y_len, y_len, dtype=torch.bool), diagonal=1),
        (x_len, 0),
        value=False,
    )
    xy_attn_mask = (
        torch.concat([x_attn_mask_pad, y_attn_mask], dim=0)
        .unsqueeze(0)
        .expand(bsz * model.num_head, -1, -1)
        .view(bsz, model.num_head, src_len, src_len)
        .to(device=x.device, dtype=torch.bool)
    )

    token_counter = 0
    curr_ptr = prefix_len
    for idx in range(1500):
        token_counter += 1
        if xy_attn_mask is not None:
            xy_dec, k_cache, v_cache = model.t2s_transformer.process_prompt(xy_pos, xy_attn_mask, None)
        else:
            xy_dec, k_cache, v_cache = model.t2s_transformer.decode_next_token(xy_pos, k_cache, v_cache)

        logits = model.ar_predict_layer(xy_dec[:, -1])
        if idx == 0:
            xy_attn_mask = None
        if idx < 11:
            logits = logits[:, :-1]

        samples = _ref_sample(
            logits,
            y,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
        )[0]
        y = torch.concat([y, samples], dim=1)

        if early_stop_num != -1 and (y.shape[1] - prefix_len) > early_stop_num:
            stop = True

        if torch.argmax(logits, dim=-1)[0] == model.EOS or samples[0, 0] == model.EOS:
            stop = True
            y = y[:, :-1]
            token_counter -= 1

        if idx == 1499:
            stop = True

        if stop:
            if y.shape[1] == 0:
                y = torch.concat([y, torch.zeros_like(samples)], dim=1)
            if streaming_mode:
                yield y[:, curr_ptr:] if curr_ptr < y.shape[1] else None, True
            break

        if streaming_mode and (mute_emb_sim_matrix is not None) and (token_counter >= chunk_length + check_token_num):
            score = mute_emb_sim_matrix[y[0, curr_ptr:]] - chunk_split_thershold
            score[score < 0] = -1
            score[:-1] = score[:-1] + score[1:]
            argmax_idx = score.argmax()
            if score[argmax_idx] >= 0 and argmax_idx + 1 >= chunk_length:
                yield y[:, curr_ptr:], False
                token_counter -= argmax_idx + 1
                curr_ptr += argmax_idx + 1
        elif streaming_mode and (mute_emb_sim_matrix is None) and (token_counter >= chunk_length):
            yield y[:, -token_counter:], False
            curr_ptr += token_counter
            token_counter = 0

        y_emb = model.ar_audio_embedding(y[:, -1:])
        xy_pos = y_emb * model.ar_audio_position.x_scale + model.ar_audio_position.alpha * model.ar_audio_position.pe[
            :, y_len + idx
        ].to(dtype=y_emb.dtype, device=y_emb.device)

    if not streaming_mode:
        if ref_free:
            yield y, 0
        yield y, idx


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


class TestTrtArContracts(unittest.TestCase):
    def test_no_torchscript_on_t2s_classes(self):
        self.assertIs(type(t2s_model.T2SMLP), type)
        self.assertIs(type(t2s_model.T2SBlock), type)
        self.assertIs(type(t2s_model.T2STransformer), type)
        for cls in (t2s_model.T2SMLP, t2s_model.T2SBlock, t2s_model.T2STransformer):
            self.assertNotIn("@torch.jit.script", inspect.getsource(cls))
            self.assertFalse(hasattr(cls, "_c"))

    def test_graph_version_and_builder_opt_level_5(self):
        self.assertEqual(trt_ar.GRAPH_VERSION, "unified-dual-profile-transformer-v3")
        src = inspect.getsource(trt_ar.prepare)
        self.assertIn("builder_optimization_level = 5", src)
        self.assertIn("k_new", src)
        self.assertIn("v_new", src)
        self.assertIn("attn_mask", src)

    def test_share_device_memory_and_fork(self):
        class FakeContext:
            def __init__(self, owns_memory=True):
                self.owns_memory = owns_memory
                self.bound_ptr = None
                self.bound_size = None

            def set_device_memory_v2(self, ptr, size):
                self.bound_ptr = ptr
                self.bound_size = size

        class FakeTrtEngine:
            def __init__(self, mem_size):
                self.device_memory_size_v2 = mem_size
                self.without_mem_calls = 0

            def create_execution_context_without_device_memory(self):
                self.without_mem_calls += 1
                return FakeContext(owns_memory=False)

        def make_engine(mem_size):
            eng = object.__new__(trt_ar.Engine)
            eng.log = None
            eng.runtime = None
            eng.engine = FakeTrtEngine(mem_size)
            eng.context = FakeContext(owns_memory=True)
            eng._shared_device_memory = None
            eng.outputs = {}
            eng.calls = 0
            return eng

        e1 = make_engine(1024)
        e2 = make_engine(4096)
        e3 = make_engine(2048)
        e0 = make_engine(0)

        shared = trt_ar.Engine.share_device_memory([e1, e2, e3, e2, None, e0], device="cpu")
        self.assertIsNotNone(shared)
        self.assertEqual(shared.dtype, torch.uint8)
        self.assertEqual(shared.numel(), 4096)

        for eng in (e1, e2, e3):
            self.assertEqual(eng.engine.without_mem_calls, 1)
            self.assertIs(eng._shared_device_memory, shared)
            self.assertFalse(eng.context.owns_memory)
            self.assertEqual(eng.context.bound_ptr, shared.data_ptr())
            self.assertEqual(eng.context.bound_size, 4096)

        self.assertEqual(e0.engine.without_mem_calls, 1)
        self.assertIsNone(e0.context.bound_ptr)
        self.assertIs(e0._shared_device_memory, shared)

        forked = e2.fork()
        self.assertEqual(e2.engine.without_mem_calls, 2)
        self.assertIs(forked._shared_device_memory, shared)
        self.assertEqual(forked.context.bound_ptr, shared.data_ptr())
        self.assertEqual(forked.context.bound_size, 4096)

    def test_legacy_v1_manifest_rejected_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for old_ver in ("fixed-mask-split-transformer-v1", "inplace-kv-split-transformer-v2"):
                (d / "manifest.json").write_text(
                    json.dumps(
                        {
                            "validated": True,
                            "identity": {"graphVersion": old_ver},
                            "plans": {},
                        }
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(CacheCompatibilityError) as ctx:
                    trt_ar.Transformer(d, {"models": {"gpt": "unused"}}, fallback=None)
                msg = str(ctx.exception)
                self.assertIn(old_ver, msg)
                self.assertIn("unified-dual-profile-transformer-v3", msg)

    def test_all_engines_and_single_kv_step_simulation(self):
        # Simulate Transformer on CPU without invoking TRT runtime
        cfg = _make_small_config(n_layer=2, hidden_dim=64, head=4, vocab_size=65)
        torch.manual_seed(42)
        min_model = minimal_t2s.Text2SemanticDecoder(cfg).eval()
        max_len = 24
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
            def __init__(self):
                self.calls = 0
                self.outputs = {}
                self.context = None

            def __call__(self, inputs, outputs=None):
                h, k_new, v_new = min_model.t2s_transformer.forward_unified(
                    inputs["x"],
                    inputs["k_cache"],
                    inputs["v_cache"],
                    inputs["attn_mask"],
                )
                self.outputs["hidden"] = h
                self.outputs["k_new"] = k_new
                self.outputs["v_new"] = v_new
                self.context = MockContext({**inputs, **self.outputs})
                self.calls += 1
                return self.outputs

        tr = object.__new__(trt_ar.Transformer)
        tr.unified = True
        tr.prefill = MockUnifiedEngine()
        tr.step = MockUnifiedEngine()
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
        tr.graph_contexts = []
        tr.graph_hidden = None
        tr.graph_error = None
        tr.graph_setup_ms = 0.0
        tr.graph_attempted = True
        tr.graph_replays = 0
        tr.capture_enabled = False
        tr.length = 0

        self.assertEqual(tr.all_engines(), [tr.prefill, tr.step])
        tr.graph_contexts = [tr.step]
        self.assertEqual(tr.all_engines(), [tr.prefill, tr.step])

        # Test process_prompt + 6 decode steps vs reference minimal_t2s PyTorch path
        n = 16
        px = torch.randn((1, n, dim))
        pm = torch.triu(torch.ones((n, n), dtype=torch.bool), 1)
        with torch.no_grad():
            h_tr, k_tr, v_tr = tr.process_prompt(px, pm)
            h_ref, k_ref, v_ref = min_model.t2s_transformer.process_prompt(px, pm)
            self.assertTrue(torch.allclose(h_tr, h_ref, atol=1e-5))
            self.assertEqual(tr.length, n)
            self.assertEqual(int(tr.step_idx.item()), n)
            self.assertFalse(bool(tr.step_mask[0, 0, 0, n - 1].item()))
            self.assertTrue(bool(tr.step_mask[0, 0, 0, n].item()))

            for step_i in range(6):
                sx = torch.randn((1, 1, dim))
                h_tr, k_tr, v_tr = tr.decode_next_token(sx, k_tr, v_tr)
                h_ref, k_ref, v_ref = min_model.t2s_transformer.decode_next_token(sx, k_ref, v_ref)
                self.assertLess((h_tr - h_ref).abs().max().item(), 1e-5, f"Mismatch at step {step_i}")
                for layer_i in range(n_layers):
                    self.assertLess((k_tr[layer_i][:, : tr.length] - k_ref[layer_i]).abs().max().item(), 1e-5)
                    self.assertLess((v_tr[layer_i][:, : tr.length] - v_ref[layer_i]).abs().max().item(), 1e-5)

        state = tr.binding_state()
        self.assertEqual(len(state), 1)
        self.assertEqual(
            set(state[0]["buffers"].keys()),
            {"x", "k_cache", "v_cache", "attn_mask", "hidden", "k_new", "v_new"},
        )

    def test_ensure_fallback_device_moves_blocks_and_mlp(self):
        cfg = _make_small_config(n_layer=2, hidden_dim=32, head=4, vocab_size=33)
        model = t2s_model.Text2SemanticDecoder(cfg).eval()
        moved = []

        orig_move = trt_ar._move_tensor_attr

        def spy_move(obj, attr, device):
            moved.append((type(obj).__name__, attr, device))
            return orig_move(obj, attr, device)

        tr = object.__new__(trt_ar.Transformer)
        tr.fallback = model.t2s_transformer
        # Pass meta device string mismatch by temporarily checking with a fake sentinel device
        orig_w = model.t2s_transformer.blocks[0].qkv_w
        trt_ar._move_tensor_attr = spy_move
        try:
            # Force mismatch check to enter loop by targeting 'meta' via a tiny wrapper tensor
            fake_block = type("FakeBlock", (), {"qkv_w": torch.empty(1, device="meta"), "mlp": None})()
            tr.fallback = type("FakeFallback", (), {"blocks": [fake_block]})()
            tr._ensure_fallback_device(torch.device("cpu"))
        except NotImplementedError:
            # Moving a meta tensor to cpu raises NotImplementedError, which confirms the move was attempted
            pass
        finally:
            trt_ar._move_tensor_attr = orig_move
            model.t2s_transformer.blocks[0].qkv_w = orig_w
        self.assertTrue(any(attr == "qkv_w" for _, attr, _ in moved))


class TestUtilsSamplingEquivalence(unittest.TestCase):
    def test_logits_to_probs_and_sample_exact_match_and_rng(self):
        cases = [
            dict(top_p=0.8, top_k=5, temperature=0.7, repetition_penalty=1.35, prev_kind="dups"),
            dict(top_p=1.0, top_k=5, temperature=0.7, repetition_penalty=1.35, prev_kind="dups"),
            dict(top_p=0.8, top_k=None, temperature=1.0, repetition_penalty=1.0, prev_kind="none"),
            dict(top_p=0.9, top_k=10, temperature=0.8, repetition_penalty=1.35, prev_kind="empty"),
            dict(top_p=0.8, top_k=5, temperature=0.7, repetition_penalty=1.35, prev_kind="int32"),
        ]
        for idx, case in enumerate(cases):
            torch.manual_seed(9001 + idx)
            base_logits = torch.randn((1, 1025), dtype=torch.float32) * 3.0
            if case["prev_kind"] == "dups":
                prev = torch.tensor([[3, 17, 3, 42, 100, 17]], dtype=torch.int64)
            elif case["prev_kind"] == "int32":
                prev = torch.tensor([[3, 17, 42]], dtype=torch.int32)
            elif case["prev_kind"] == "empty":
                prev = torch.zeros((1, 0), dtype=torch.int64)
            else:
                prev = None

            kwargs = {k: v for k, v in case.items() if k != "prev_kind"}

            logits_ref = base_logits.clone()
            torch.manual_seed(9001)
            tok_ref, probs_ref = _ref_sample(logits_ref, previous_tokens=prev, **kwargs)
            rng_after_ref = torch.randn(16)

            logits_opt = base_logits.clone()
            torch.manual_seed(9001)
            tok_opt, probs_opt = ar_utils.sample(logits_opt, previous_tokens=prev, **kwargs)
            rng_after_opt = torch.randn(16)

            self.assertTrue(torch.allclose(probs_opt, probs_ref, atol=0.0, rtol=0.0), f"probs mismatch in {case}")
            self.assertTrue(torch.equal(tok_opt, tok_ref), f"token mismatch in {case}")
            self.assertTrue(torch.equal(logits_opt, logits_ref), f"in-place logits mismatch in {case}")
            self.assertTrue(torch.equal(rng_after_opt, rng_after_ref), f"RNG drift in {case}")


class TestEagerStaticKvAndInferPanelEquivalence(unittest.TestCase):
    def _build_model(self):
        cfg = _make_small_config(n_layer=2, hidden_dim=64, head=4, vocab_size=65)
        torch.manual_seed(9001)
        model = t2s_model.Text2SemanticDecoder(cfg).eval()
        # Bias EOS slightly so natural EOS occurs within ~20-40 steps
        with torch.no_grad():
            model.ar_predict_layer.weight[model.EOS] *= 1.8
        return model

    def test_static_kv_cache_matches_cat_with_growth_and_batch_shrink(self):
        cfg = _make_small_config(n_layer=2, hidden_dim=64, head=4, vocab_size=65)
        torch.manual_seed(77)
        model = t2s_model.Text2SemanticDecoder(cfg).eval()
        tr = model.t2s_transformer

        with torch.no_grad():
            x0 = torch.randn((2, 6, 64))
            mask = torch.triu(torch.ones((2, 4, 6, 6), dtype=torch.bool), 1)
            h_fast, k_fast, v_fast = tr.process_prompt(x0, mask)

            # Force a small backing buffer to exercise dynamic capacity growth
            tr._kv_k_buf = tr._kv_k_buf[:, :, :8, :].contiguous()
            tr._kv_v_buf = tr._kv_v_buf[:, :, :8, :].contiguous()
            k_fast = [tr._kv_k_buf[i, :, :6, :] for i in range(2)]
            v_fast = [tr._kv_v_buf[i, :, :6, :] for i in range(2)]

            # Reference using per-block torch.cat directly
            h_ref = x0
            k_ref, v_ref = [], []
            for i in range(2):
                h_ref, ki, vi = tr.blocks[i].process_prompt(h_ref, mask)
                k_ref.append(ki)
                v_ref.append(vi)
            self.assertTrue(torch.allclose(h_fast, h_ref, atol=1e-6))

            for step in range(5):
                sx = torch.randn((2, 1, 64))
                h_fast, k_fast, v_fast = tr.decode_next_token(sx, k_fast, v_fast)
                h_ref = sx
                for i in range(2):
                    h_ref, k_ref[i], v_ref[i] = tr.blocks[i].decode_next_token(h_ref, k_ref[i], v_ref[i])
                self.assertLess((h_fast - h_ref).abs().max().item(), 1e-6)

            # Simulate infer_panel_batch_infer batch shrink via index_select
            keep = torch.tensor([1], dtype=torch.int64)
            k_fast = [torch.index_select(t, 0, keep) for t in k_fast]
            v_fast = [torch.index_select(t, 0, keep) for t in v_fast]
            k_ref = [torch.index_select(t, 0, keep) for t in k_ref]
            v_ref = [torch.index_select(t, 0, keep) for t in v_ref]

            sx1 = torch.randn((1, 1, 64))
            h_fast, k_fast, v_fast = tr.decode_next_token(sx1, k_fast, v_fast)
            h_ref = sx1
            for i in range(2):
                h_ref, k_ref[i], v_ref[i] = tr.blocks[i].decode_next_token(h_ref, k_ref[i], v_ref[i])
            self.assertLess((h_fast - h_ref).abs().max().item(), 1e-6)

    def test_infer_panel_naive_non_streaming_eos_and_early_stop(self):
        model = self._build_model()
        torch.manual_seed(11)
        x = torch.randint(0, 32, (1, 10), dtype=torch.int64)
        x_lens = torch.tensor([10], dtype=torch.int64)
        prompts = torch.randint(0, 64, (1, 12), dtype=torch.int64)
        bert = torch.randn((1, 1024, 10))

        # Force EOS at a controlled step by checking natural + boosted EOS
        with torch.no_grad():
            for early_stop in (-1, 5, 17):
                torch.manual_seed(9001)
                y_ref, idx_ref = next(
                    _ref_infer_panel_naive(
                        model, x, x_lens, prompts, bert, top_k=5, top_p=0.8, temperature=0.7, early_stop_num=early_stop
                    )
                )
                torch.manual_seed(9001)
                y_opt, idx_opt = next(
                    model.infer_panel_naive(
                        x, x_lens, prompts, bert, top_k=5, top_p=0.8, temperature=0.7, early_stop_num=early_stop
                    )
                )
                self.assertEqual(idx_opt, idx_ref, f"idx mismatch for early_stop={early_stop}")
                self.assertTrue(torch.equal(y_opt, y_ref), f"tokens mismatch for early_stop={early_stop}")

    def test_infer_panel_naive_eos_rollback_all_batch_offsets(self):
        # Force EOS at exact steps 11, 12, 13, 14 (offsets 0, 1, 2, 3 in K=4 batch) and verify exact rollback.
        for target_eos_step in (11, 12, 13, 14):
            model = self._build_model()
            orig_predict = model.ar_predict_layer
            state = {"step": 0}

            class ScriptedPredict(torch.nn.Module):
                def __init__(self, orig, st, target):
                    super().__init__()
                    self.orig = orig
                    self.st = st
                    self.target = target

                def forward(self, h):
                    logits = self.orig(h).clone()
                    if self.st["step"] == self.target:
                        logits[:, :] = -20.0
                        logits[:, model.EOS] = 20.0
                    else:
                        logits[:, model.EOS] = -20.0
                    self.st["step"] += 1
                    return logits

            model.ar_predict_layer = ScriptedPredict(orig_predict, state, target_eos_step)
            torch.manual_seed(55)
            x = torch.randint(0, 32, (1, 8), dtype=torch.int64)
            x_lens = torch.tensor([8], dtype=torch.int64)
            prompts = torch.randint(0, 64, (1, 10), dtype=torch.int64)
            bert = torch.randn((1, 1024, 8))

            with torch.no_grad():
                state["step"] = 0
                torch.manual_seed(9001)
                y_ref, idx_ref = next(
                    _ref_infer_panel_naive(model, x, x_lens, prompts, bert, top_k=5, top_p=0.8, temperature=0.7)
                )
                state["step"] = 0
                torch.manual_seed(9001)
                y_opt, idx_opt = next(
                    model.infer_panel_naive(x, x_lens, prompts, bert, top_k=5, top_p=0.8, temperature=0.7)
                )
                self.assertEqual(idx_opt, target_eos_step)
                self.assertEqual(idx_opt, idx_ref)
                self.assertEqual(y_opt.shape[1], prompts.shape[1] + target_eos_step)
                self.assertTrue(torch.equal(y_opt, y_ref))

    def test_infer_panel_naive_streaming_fixed_and_mute_exact_with_interleaved_rng(self):
        model = self._build_model()
        torch.manual_seed(22)
        x = torch.randint(0, 32, (1, 10), dtype=torch.int64)
        x_lens = torch.tensor([10], dtype=torch.int64)
        prompts = torch.randint(0, 64, (1, 12), dtype=torch.int64)
        bert = torch.randn((1, 1024, 10))
        mute_sim = torch.rand(model.vocab_size) * 0.9

        for name, mute_mat in [("fixed", None), ("mute", mute_sim)]:
            with torch.no_grad():
                torch.manual_seed(9001)
                ref_chunks = []
                for chunk, is_final in _ref_infer_panel_naive(
                    model,
                    x,
                    x_lens,
                    prompts,
                    bert,
                    top_k=5,
                    top_p=0.8,
                    temperature=0.7,
                    early_stop_num=45,
                    streaming_mode=True,
                    chunk_length=8,
                    mute_emb_sim_matrix=mute_mat,
                ):
                    ref_chunks.append((chunk.clone() if chunk is not None else None, is_final))
                    # Simulate vits_model.decode_streaming consuming global RNG on each chunk
                    _ = torch.randn(32)

                torch.manual_seed(9001)
                opt_chunks = []
                for chunk, is_final in model.infer_panel_naive(
                    x,
                    x_lens,
                    prompts,
                    bert,
                    top_k=5,
                    top_p=0.8,
                    temperature=0.7,
                    early_stop_num=45,
                    streaming_mode=True,
                    chunk_length=8,
                    mute_emb_sim_matrix=mute_mat,
                ):
                    opt_chunks.append((chunk.clone() if chunk is not None else None, is_final))
                    _ = torch.randn(32)

                self.assertEqual(len(opt_chunks), len(ref_chunks), f"chunk count mismatch ({name})")
                for c_idx, ((c_opt, f_opt), (c_ref, f_ref)) in enumerate(zip(opt_chunks, ref_chunks)):
                    self.assertEqual(f_opt, f_ref, f"is_final mismatch at chunk {c_idx} ({name})")
                    if c_ref is None:
                        self.assertIsNone(c_opt)
                    else:
                        self.assertTrue(torch.equal(c_opt, c_ref), f"chunk {c_idx} tokens mismatch ({name})")

    def test_infer_panel_naive_ref_free_and_cancel_hook(self):
        model = self._build_model()
        torch.manual_seed(33)
        x = torch.randint(0, 32, (1, 8), dtype=torch.int64)
        x_lens = torch.tensor([8], dtype=torch.int64)
        bert = torch.randn((1, 1024, 8))

        with torch.no_grad():
            torch.manual_seed(9001)
            y_ref, idx_ref = next(
                _ref_infer_panel_naive(model, x, x_lens, None, bert, top_k=5, top_p=0.8, temperature=0.7, early_stop_num=14)
            )
            torch.manual_seed(9001)
            y_opt, idx_opt = next(
                model.infer_panel_naive(x, x_lens, None, bert, top_k=5, top_p=0.8, temperature=0.7, early_stop_num=14)
            )
            self.assertEqual(idx_opt, idx_ref)
            self.assertTrue(torch.equal(y_opt, y_ref))

            # Cancellation hook test
            class Cancelled(BaseException):
                pass

            calls = {"n": 0}

            def check_cancel():
                calls["n"] += 1
                if calls["n"] >= 6:
                    raise Cancelled()

            model._check_cancel = check_cancel
            try:
                with self.assertRaises(Cancelled):
                    next(model.infer_panel_naive(x, x_lens, None, bert, top_k=5, top_p=0.8, temperature=0.7, early_stop_num=30))
                self.assertEqual(calls["n"], 6)
            finally:
                delattr(model, "_check_cancel")


if __name__ == "__main__":
    unittest.main()
