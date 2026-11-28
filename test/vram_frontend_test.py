import copy
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import onnxruntime
import torch
import torch.nn.functional as F
from transformers import BertConfig, BertForMaskedLM

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / ".sovitskit" / "runtimes" / "gpt-sovits" / "source"
if not SOURCE_DIR.is_dir():
    raise unittest.SkipTest("Prepared local GPT-SoVITS runtime source not found under .sovitskit/runtimes/gpt-sovits/source")
GPT_SOVITS_DIR = SOURCE_DIR / "GPT_SoVITS"
G2PW_MODEL_DIR = GPT_SOVITS_DIR / "text" / "G2PWModel"

for p in (str(GPT_SOVITS_DIR / "eres2net"), str(GPT_SOVITS_DIR), str(SOURCE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

_prev_cwd = os.getcwd()
try:
    os.chdir(SOURCE_DIR)
    from TTS_infer_pack.TextPreprocessor import TextPreprocessor, _same_device
    from text.g2pw import onnx_api
finally:
    os.chdir(_prev_cwd)


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [101] + [200 + (ord(ch) % (self.vocab_size - 205)) for ch in text] + [102]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "token_type_ids": torch.zeros_like(input_ids),
            "attention_mask": torch.ones_like(input_ids),
        }


def _make_small_bert(seed: int = 2026) -> BertForMaskedLM:
    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return BertForMaskedLM(cfg).eval()


class TestG2PWCpuDefaultAndSessionOptions(unittest.TestCase):
    def _build_converter_with_mocked_session(self, env: dict, device_arg=None, available_providers=None):
        captured = {}

        class _CapturingSession:
            def __init__(self, onnx_path, sess_options=None, providers=None):
                captured["onnx_path"] = onnx_path
                captured["sess_options"] = sess_options
                captured["providers"] = list(providers) if providers is not None else None

        with tempfile.TemporaryDirectory() as tmpdir:
            fp32_path = os.path.join(tmpdir, "g2pW.onnx")
            Path(fp32_path).write_bytes(b"fp32-stub")

            def fake_base_init(
                self_obj,
                model_dir="G2PWModel/",
                style="bopomofo",
                model_source=None,
                enable_non_tradional_chinese=False,
            ):
                self_obj.model_dir = model_dir
                self_obj.labels = ["a1"]

            avail_mock = mock.MagicMock(
                return_value=available_providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            preload_mock = mock.MagicMock()

            with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(onnx_api._G2PWBaseOnnxConverter, "__init__", fake_base_init), \
                mock.patch.object(onnxruntime, "InferenceSession", _CapturingSession), \
                mock.patch.object(onnxruntime, "get_available_providers", avail_mock), \
                mock.patch.object(onnxruntime, "preload_dlls", preload_mock, create=True):
                converter = onnx_api.G2PWOnnxConverter(model_dir=tmpdir, device=device_arg)

            captured["avail_called"] = avail_mock.called
            captured["preload_called"] = preload_mock.called
            captured["expected_fp32_path"] = fp32_path
            return converter, captured

    def test_defaults_to_cpu_fp32_without_touching_cuda(self):
        conv, cap = self._build_converter_with_mocked_session(env={})
        self.assertEqual(conv.device, "cpu")
        self.assertEqual(conv.providers, ["CPUExecutionProvider"])
        self.assertEqual(cap["providers"], ["CPUExecutionProvider"])
        self.assertEqual(cap["onnx_path"], cap["expected_fp32_path"])
        # Must NOT probe CUDA providers or preload CUDA DLLs in default CPU mode
        self.assertFalse(cap["avail_called"])
        self.assertFalse(cap["preload_called"])

        so = cap["sess_options"]
        self.assertEqual(so.graph_optimization_level, onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL)
        self.assertEqual(so.execution_mode, onnxruntime.ExecutionMode.ORT_SEQUENTIAL)
        self.assertEqual(so.intra_op_num_threads, 4)
        self.assertEqual(conv.intra_op_num_threads, 4)
        self.assertEqual(so.inter_op_num_threads, 1)
        self.assertTrue(so.enable_cpu_mem_arena)
        self.assertTrue(so.enable_mem_pattern)

    def test_thread_precedence_and_clamp_in_converter(self):
        _, cap = self._build_converter_with_mocked_session(env={"OMP_NUM_THREADS": "3"})
        self.assertEqual(cap["sess_options"].intra_op_num_threads, 3)

        _, cap = self._build_converter_with_mocked_session(
            env={"OMP_NUM_THREADS": "3", "SOVITSKIT_G2PW_THREADS": "6"}
        )
        self.assertEqual(cap["sess_options"].intra_op_num_threads, 6)

        _, cap = self._build_converter_with_mocked_session(env={"SOVITSKIT_G2PW_THREADS": "99"})
        self.assertEqual(cap["sess_options"].intra_op_num_threads, 8)

        _, cap = self._build_converter_with_mocked_session(env={"SOVITSKIT_G2PW_THREADS": "0"})
        self.assertEqual(cap["sess_options"].intra_op_num_threads, 1)

    def test_explicit_cuda_opt_in_and_cpu_fallback(self):
        conv, cap = self._build_converter_with_mocked_session(
            env={"SOVITSKIT_G2PW_DEVICE": "cuda"},
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(conv.device, "cuda")
        self.assertEqual(cap["providers"], ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertTrue(cap["avail_called"])

        conv_fb, cap_fb = self._build_converter_with_mocked_session(
            env={"SOVITSKIT_G2PW_DEVICE": "cuda"},
            available_providers=["CPUExecutionProvider"],
        )
        self.assertEqual(conv_fb.device, "cpu")
        self.assertEqual(cap_fb["providers"], ["CPUExecutionProvider"])


class TestTextPreprocessorDeviceAndDtype(unittest.TestCase):
    def test_backward_compatible_three_arg_init_infers_bert_device_and_keeps_fp32(self):
        model = _make_small_bert(101)
        tok = _DummyTokenizer()
        tp = TextPreprocessor(model, tok, torch.device("cpu"))
        self.assertEqual(tp.device, torch.device("cpu"))
        self.assertEqual(tp.bert_device, torch.device("cpu"))
        self.assertEqual(next(tp.bert_backbone.parameters()).dtype, torch.float32)

        out = tp.get_bert_feature("早上好呀", [2, 2, 2, 2])
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), (64, 8))

    def test_bert_device_auto_inferred_from_model_when_target_device_differs(self):
        model = _make_small_bert(102)
        tok = _DummyTokenizer()
        # Even if target device is 'cuda' (not touched here), bert_device is inferred from CPU model params
        tp = TextPreprocessor(model, tok, "cuda")
        self.assertEqual(tp.device, "cuda")
        self.assertEqual(tp.bert_device, torch.device("cpu"))

    def test_explicit_cpu_bf16_vs_fp32_accuracy_and_validation(self):
        model_fp32 = _make_small_bert(2026)
        model_bf16 = copy.deepcopy(model_fp32)
        tok = _DummyTokenizer()

        tp_fp32 = TextPreprocessor(model_fp32, tok, torch.device("cpu"), bert_device="cpu", bert_cpu_dtype="fp32")
        tp_bf16 = TextPreprocessor(model_bf16, tok, torch.device("cpu"), bert_device="cpu", bert_cpu_dtype="bf16")

        self.assertEqual(tp_fp32.bert_cpu_dtype, "fp32")
        self.assertEqual(tp_bf16.bert_cpu_dtype, "bf16")
        self.assertEqual(next(tp_fp32.bert_backbone.parameters()).dtype, torch.float32)
        self.assertEqual(next(tp_bf16.bert_backbone.parameters()).dtype, torch.bfloat16)

        text = "早上好今天一起把事情做好"
        word2ph = [2] * len(text)
        feat_fp32 = tp_fp32.get_bert_feature(text, word2ph)
        feat_bf16 = tp_bf16.get_bert_feature(text, word2ph)

        self.assertEqual(feat_fp32.dtype, torch.float32)
        self.assertEqual(feat_bf16.dtype, torch.bfloat16)
        self.assertEqual(tuple(feat_bf16.shape), tuple(feat_fp32.shape))

        cos = F.cosine_similarity(feat_fp32.float().reshape(1, -1), feat_bf16.float().reshape(1, -1)).item()
        self.assertGreater(cos, 0.999)

        # Reject invalid/lossy dtypes like int8 or fp16 on CPU
        with self.assertRaises(ValueError):
            TextPreprocessor(_make_small_bert(1), tok, "cpu", bert_device="cpu", bert_cpu_dtype="int8")

    def test_cross_device_transfer_occurs_once_after_repeat_interleave(self):
        model = _make_small_bert(303)
        tok = _DummyTokenizer()
        tp = TextPreprocessor(model, tok, torch.device("cpu"), bert_device="cpu", bert_cpu_dtype="bf16")

        transfer_calls = []
        orig_to = torch.Tensor.to

        def spy_to(self_tensor, *args, **kwargs):
            if args and isinstance(args[0], torch.device) and args[0].type == "meta":
                transfer_calls.append((tuple(self_tensor.shape), self_tensor.dtype, self_tensor.is_contiguous()))
                return self_tensor
            return orig_to(self_tensor, *args, **kwargs)

        tp.device = torch.device("meta")
        with mock.patch.object(torch.Tensor, "to", spy_to):
            out = tp.get_bert_feature("早上好", [2, 2, 1])

        self.assertEqual(tuple(out.shape), (64, 5))
        # Exactly one contiguous transfer of the final transposed [hidden, total_phones] tensor
        self.assertEqual(transfer_calls, [((64, 5), torch.bfloat16, True)])

    def test_same_device_helper(self):
        self.assertTrue(_same_device(torch.device("cpu"), torch.device("cpu")))
        self.assertTrue(_same_device(torch.device("cuda"), torch.device("cuda", 0)))
        self.assertTrue(_same_device(torch.device("cuda", 0), torch.device("cuda")))
        self.assertFalse(_same_device(torch.device("cuda", 0), torch.device("cuda", 1)))
        self.assertFalse(_same_device(torch.device("cpu"), torch.device("cuda", 0)))


class TestTextPreprocessorLookaheadPrefetch(unittest.TestCase):
    def _make_tp_with_stub_extract(self, delay_sec: float = 0.0):
        model = _make_small_bert(404)
        tok = _DummyTokenizer()
        tp = TextPreprocessor(model, tok, torch.device("cpu"), bert_device="cpu", bert_cpu_dtype="fp32")
        state = {"calls": [], "active": 0, "max_active": 0, "lock": threading.Lock()}

        def fake_get_phones_and_bert(text, language, version, final=False):
            with tp.bert_lock:
                with state["lock"]:
                    state["active"] += 1
                    state["max_active"] = max(state["max_active"], state["active"])
                    state["calls"].append((text, language, version, threading.get_ident()))
                try:
                    if delay_sec > 0:
                        time.sleep(delay_sec)
                    word2ph = [2] * len(text)
                    feat = tp.get_bert_feature(text, word2ph)
                    phones = list(range(len(text) * 2))
                    return phones, feat, text
                finally:
                    with state["lock"]:
                        state["active"] -= 1

        tp.get_phones_and_bert = fake_get_phones_and_bert
        return tp, state

    def test_prefetch_hit_and_pop_semantics(self):
        tp, state = self._make_tp_with_stub_extract(delay_sec=0.01)
        main_tid = threading.get_ident()
        try:
            texts = ["第一句话。", "第二句话。", "第三句话。"]
            submitted = tp.prefetch_texts(texts, "zh", version="v2")
            self.assertEqual(submitted, 3)

            results = [tp.get_prefetched_or_extract(t, "zh", version="v2") for t in texts]
            # Each sentence computed exactly once on the background worker thread
            self.assertEqual(len(state["calls"]), 3)
            self.assertTrue(all(tid != main_tid for _, _, _, tid in state["calls"]))

            # Verify output matches synchronous extraction exactly
            for t, (phones, feat, norm) in zip(texts, results):
                ref_phones, ref_feat, ref_norm = tp.segment_and_extract_feature_for_text(t, "zh", version="v2")
                self.assertEqual(phones, ref_phones)
                self.assertEqual(norm, ref_norm)
                self.assertTrue(torch.equal(feat, ref_feat))

            # Popped entries are no longer cached; subsequent lookup extracts synchronously
            count_before = len(state["calls"])
            tp.get_prefetched_or_extract("第一句话。", "zh", version="v2")
            self.assertEqual(len(state["calls"]), count_before + 1)
            self.assertEqual(state["calls"][-1][3], main_tid)
        finally:
            tp.clear_prefetch()

    def test_prefetch_miss_falls_back_synchronously(self):
        tp, state = self._make_tp_with_stub_extract()
        main_tid = threading.get_ident()
        try:
            phones, feat, norm = tp.get_prefetched_or_extract("未预取句子。", "zh", version="v2")
            self.assertEqual(norm, "未预取句子。")
            self.assertEqual(len(phones), len("未预取句子。") * 2)
            self.assertEqual(tuple(feat.shape), (64, len("未预取句子。") * 2))
            self.assertEqual(len(state["calls"]), 1)
            self.assertEqual(state["calls"][0][3], main_tid)
        finally:
            tp.clear_prefetch()

    def test_clear_prefetch_cancels_pending_and_prevents_stale_cache(self):
        tp, state = self._make_tp_with_stub_extract(delay_sec=0.05)
        try:
            texts = [f"取消测试句{i}。" for i in range(6)]
            tp.prefetch_texts(texts, "zh", version="v2")
            # Wait briefly so task 0 starts, then clear
            time.sleep(0.015)
            tp.clear_prefetch()
            # Give in-flight task 0 time to finish
            time.sleep(0.08)

            # Pending tasks must have been cancelled (fewer than 6 executed)
            self.assertLess(len(state["calls"]), 6)
            # Stale result from in-flight task 0 must NOT enter cache
            with tp._prefetch_lock:
                self.assertEqual(len(tp._prefetch_results), 0)
                self.assertEqual(len(tp._prefetch_futures), 0)
        finally:
            tp.clear_prefetch()

    def test_bounded_cache_and_bert_lock_serialization(self):
        tp, state = self._make_tp_with_stub_extract(delay_sec=0.02)
        tp._prefetch_max_entries = 2
        try:
            submitted = tp.prefetch_texts(["甲句。", "乙句。", "丙句。", "丁句。"], "zh", version="v2")
            self.assertEqual(submitted, 2)

            # Concurrently extract on main thread while background thread is active
            tp.segment_and_extract_feature_for_text("主线程句。", "zh", version="v2")
            tp.get_prefetched_or_extract("甲句。", "zh", version="v2")
            tp.get_prefetched_or_extract("乙句。", "zh", version="v2")
            # bert_lock guarantees no concurrent execution overlap
            self.assertEqual(state["max_active"], 1)
        finally:
            tp.clear_prefetch()


if __name__ == "__main__":
    unittest.main()
