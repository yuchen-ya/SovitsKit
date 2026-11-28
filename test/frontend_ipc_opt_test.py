import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from transformers import BertConfig, BertForMaskedLM, BertModel

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / ".sovitskit" / "runtimes" / "gpt-sovits" / "source"
if not SOURCE_DIR.is_dir():
    raise unittest.SkipTest("Prepared local GPT-SoVITS runtime source not found under .sovitskit/runtimes/gpt-sovits/source")
GPT_SOVITS_DIR = SOURCE_DIR / "GPT_SoVITS"
for p in (str(GPT_SOVITS_DIR / "eres2net"), str(GPT_SOVITS_DIR), str(SOURCE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

_prev_cwd = os.getcwd()
try:
    os.chdir(SOURCE_DIR)
    from TTS_infer_pack.TextPreprocessor import TextPreprocessor
    from text.g2pw import onnx_api
finally:
    os.chdir(_prev_cwd)


class _DummyTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def __call__(self, text: str, return_tensors: str = "pt"):
        # Produce [CLS] + one token per char + [SEP]
        ids = [101] + [200 + (ord(ch) % (self.vocab_size - 205)) for ch in text] + [102]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "token_type_ids": torch.zeros_like(input_ids),
            "attention_mask": torch.ones_like(input_ids),
        }


def _reference_get_bert_feature(bert_model, tokenizer, text: str, word2ph: list) -> torch.Tensor:
    with torch.no_grad():
        inputs = tokenizer(text, return_tensors="pt")
        res = bert_model(**inputs, output_hidden_states=True)
        res = torch.cat(res["hidden_states"][-3:-2], -1)[0].cpu()[1:-1]
    assert len(word2ph) == len(text)
    phone_level_feature = []
    for i in range(len(word2ph)):
        phone_level_feature.append(res[i].repeat(word2ph[i], 1))
    return torch.cat(phone_level_feature, dim=0).T


class TestBertPruningAndFeatureExtraction(unittest.TestCase):
    def test_pruned_masked_lm_is_bit_exact_with_original(self):
        torch.manual_seed(2026)
        cfg = BertConfig(
            vocab_size=512,
            hidden_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            intermediate_size=128,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        full_model = BertForMaskedLM(cfg).eval()
        pruned_candidate = copy.deepcopy(full_model).eval()
        tokenizer = _DummyTokenizer(cfg.vocab_size)

        text = "早上好今天一起努力"
        word2ph = [2, 2, 2, 1, 3, 2, 2, 1, 2]

        expected = _reference_get_bert_feature(full_model, tokenizer, text, word2ph)

        tp = TextPreprocessor(pruned_candidate, tokenizer, torch.device("cpu"))
        self.assertFalse(hasattr(pruned_candidate, "cls"))
        self.assertIs(tp.bert_backbone, pruned_candidate.bert)
        self.assertIsNone(tp.bert_backbone.pooler)
        self.assertEqual(len(tp.bert_backbone.encoder.layer), 4)
        self.assertEqual(tp.bert_backbone.config.num_hidden_layers, 4)
        self.assertTrue(tp._bert_pruned)

        actual = tp.get_bert_feature(text, word2ph)
        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.device, torch.device("cpu"))
        self.assertTrue(torch.equal(actual, expected), f"max diff={(actual - expected).abs().max().item()}")

        # Re-wrapping an already pruned model must be idempotent (must NOT drop another 2 layers)
        tp_again = TextPreprocessor(pruned_candidate, tokenizer, torch.device("cpu"))
        self.assertEqual(len(tp_again.bert_backbone.encoder.layer), 4)
        actual_again = tp_again.get_bert_feature(text, word2ph)
        self.assertTrue(torch.equal(actual_again, expected))

        # Re-wrapping the bare pruned backbone directly must also be idempotent
        tp_backbone = TextPreprocessor(pruned_candidate.bert, tokenizer, torch.device("cpu"))
        self.assertEqual(len(tp_backbone.bert_backbone.encoder.layer), 4)
        actual_backbone = tp_backbone.get_bert_feature(text, word2ph)
        self.assertTrue(torch.equal(actual_backbone, expected))

    def test_pruned_bert_model_with_pooler_matches_original_and_drops_pooler(self):
        torch.manual_seed(9001)
        cfg = BertConfig(
            vocab_size=512,
            hidden_size=48,
            num_hidden_layers=5,
            num_attention_heads=4,
            intermediate_size=96,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        full_model = BertModel(cfg, add_pooling_layer=True).eval()
        self.assertIsNotNone(full_model.pooler)
        pruned_candidate = copy.deepcopy(full_model).eval()
        tokenizer = _DummyTokenizer(cfg.vocab_size)

        text = "测试句子"
        word2ph = [2, 1, 2, 2]
        expected = _reference_get_bert_feature(full_model, tokenizer, text, word2ph)

        tp = TextPreprocessor(pruned_candidate, tokenizer, torch.device("cpu"))
        self.assertIsNone(tp.bert_backbone.pooler)
        self.assertEqual(len(tp.bert_backbone.encoder.layer), 3)
        actual = tp.get_bert_feature(text, word2ph)
        self.assertTrue(torch.equal(actual, expected))

    def test_get_bert_feature_skips_output_hidden_states_when_pruned(self):
        torch.manual_seed(7)
        cfg = BertConfig(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=64,
        )
        model = BertForMaskedLM(cfg).eval()
        tokenizer = _DummyTokenizer(cfg.vocab_size)
        tp = TextPreprocessor(model, tokenizer, torch.device("cpu"))

        orig_forward = tp.bert_backbone.forward
        seen_flags = []

        def spy_forward(*args, **kwargs):
            seen_flags.append(kwargs.get("output_hidden_states"))
            return orig_forward(*args, **kwargs)

        tp.bert_backbone.forward = spy_forward
        out = tp.get_bert_feature("你好", [2, 2])
        self.assertEqual(seen_flags, [False])
        self.assertEqual(tuple(out.shape), (32, 4))


class _FakeOnnxSession:
    def __init__(self, probs: np.ndarray):
        self._probs = probs
        self.last_feeds = None

    def run(self, output_names, feeds):
        self.last_feeds = feeds
        return [self._probs]


class TestG2PWOnnxApi(unittest.TestCase):
    def test_predict_matches_legacy_argmax_and_confidences(self):
        rng = np.random.default_rng(12345)
        probs = rng.random((17, 131), dtype=np.float32)
        labels = [f"ph_{i}" for i in range(131)]
        onnx_input = {
            "input_ids": np.zeros((17, 8), dtype=np.int64),
            "token_type_ids": np.zeros((17, 8), dtype=np.int64),
            "attention_masks": np.ones((17, 8), dtype=np.int64),
            "phoneme_masks": np.ones((17, 131), dtype=np.float32),
            "char_ids": np.zeros((17,), dtype=np.int64),
            "position_ids": np.zeros((17,), dtype=np.int64),
        }
        session = _FakeOnnxSession(probs)

        preds, confs = onnx_api.predict(session, onnx_input, labels)

        # Reference legacy computation
        legacy_indices = np.argmax(probs, axis=1).tolist()
        legacy_preds = [labels[idx] for idx in legacy_indices]
        legacy_confs = [row[idx] for idx, row in zip(legacy_indices, probs.tolist())]

        self.assertEqual(preds, legacy_preds)
        self.assertEqual(confs, legacy_confs)
        self.assertTrue(all(isinstance(c, float) for c in confs))

    def test_predict_handles_empty_batch(self):
        probs = np.zeros((0, 10), dtype=np.float32)
        labels = [f"ph_{i}" for i in range(10)]
        onnx_input = {
            "input_ids": np.zeros((0, 4), dtype=np.int64),
            "token_type_ids": np.zeros((0, 4), dtype=np.int64),
            "attention_masks": np.zeros((0, 4), dtype=np.int64),
            "phoneme_masks": np.zeros((0, 10), dtype=np.float32),
            "char_ids": np.zeros((0,), dtype=np.int64),
            "position_ids": np.zeros((0,), dtype=np.int64),
        }
        preds, confs = onnx_api.predict(_FakeOnnxSession(probs), onnx_input, labels)
        self.assertEqual(preds, [])
        self.assertEqual(confs, [])

    def test_resolve_g2pw_threads_env_precedence_and_clamp(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(onnx_api._resolve_g2pw_threads(), 2)
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "4"}, clear=True):
            self.assertEqual(onnx_api._resolve_g2pw_threads(), 4)
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "4", "SOVITSKIT_G2PW_THREADS": "6"}, clear=True):
            self.assertEqual(onnx_api._resolve_g2pw_threads(), 6)
        with mock.patch.dict(os.environ, {"SOVITSKIT_G2PW_THREADS": "32"}, clear=True):
            self.assertEqual(onnx_api._resolve_g2pw_threads(), 8)
        with mock.patch.dict(os.environ, {"SOVITSKIT_G2PW_THREADS": "0"}, clear=True):
            self.assertEqual(onnx_api._resolve_g2pw_threads(), 1)
        with mock.patch.dict(os.environ, {"SOVITSKIT_G2PW_THREADS": "bad", "OMP_NUM_THREADS": "3"}, clear=True):
            self.assertEqual(onnx_api._resolve_g2pw_threads(), 3)

    def test_select_g2pw_onnx_path_default_and_int8_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp32_path = os.path.join(tmp, "g2pW.onnx")
            int8_path = os.path.join(tmp, "g2pW.int8.onnx")
            Path(fp32_path).write_bytes(b"fp32")
            Path(int8_path).write_bytes(b"int8")

            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(onnx_api._select_g2pw_onnx_path(tmp), fp32_path)
            with mock.patch.dict(os.environ, {"SOVITSKIT_G2PW_INT8": "0"}, clear=True):
                self.assertEqual(onnx_api._select_g2pw_onnx_path(tmp), fp32_path)
            with mock.patch.dict(os.environ, {"SOVITSKIT_G2PW_INT8": "1"}, clear=True):
                self.assertEqual(onnx_api._select_g2pw_onnx_path(tmp), int8_path)

            os.remove(int8_path)
            with mock.patch.dict(os.environ, {"SOVITSKIT_G2PW_INT8": "1"}, clear=True):
                self.assertEqual(onnx_api._select_g2pw_onnx_path(tmp), fp32_path)


if __name__ == "__main__":
    unittest.main()
