"""MIT. Zero-dep unit tests for Round 2 zero-PyTorch native iGPU stack (ov_frontend, OvSovitsNative, worker_igpu_native)."""
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None
    _HAS_NUMPY = False

import ov_frontend
import ov_gpt_prefill
import ov_sovits
import prepare_ov_frontend
import worker_igpu_native


class _FakePort:
    def __init__(self, name, element_type="<Type: 'float32'>"):
        self.any_name = name
        self.element_type = element_type


class _FakeNumpyInferRequest:
    def __init__(self, name, compiled):
        self.name = name
        self.compiled = compiled

    def infer(self, feed):
        if self.name == "encoder":
            y = feed["y"].astype(np.float32)  # [1, 768, F] -> [1, 192, F]
            enc = y[:, :192, :] * 0.5
            mask = np.ones((1, 1, y.shape[2]), dtype=np.float32)
            return {self.compiled.outputs[0]: enc, self.compiled.outputs[1]: mask}
        if self.name == "flow_decoder":
            z = feed["latent"].astype(np.float32)  # [1, 192, F]
            m = feed["mask"].astype(np.float32)
            # Upsample 640x per frame cleanly
            base = (z[:, :1, :] * m).astype(np.float32)
            aud = np.repeat(base, 640, axis=2) * 0.1
            return {self.compiled.outputs[0]: aud}
        if self.name == "prefill":
            x = feed["x"].astype(np.float32)  # [1, S, D]
            mask = feed["attn_mask"]
            assert mask.dtype == np.bool_, f"Expected bool mask, got {mask.dtype}"
            assert mask.shape == (1, 1, x.shape[1], x.shape[1])
            s, d = x.shape[1], x.shape[2]
            last_h = x[:, -1:, :].copy()
            k_new = np.broadcast_to(x[None, :, :, :], (24, 1, s, d)).astype(np.float16).copy()
            v_new = (k_new * np.float16(0.5)).astype(np.float16)
            return {
                self.compiled.outputs[0]: last_h,
                self.compiled.outputs[1]: k_new,
                self.compiled.outputs[2]: v_new,
            }
        raise AssertionError(self.name)


class _FakeNumpyCompiled:
    def __init__(self, name):
        self.name = name
        if name == "encoder":
            self.inputs = [_FakePort("y"), _FakePort("text", "<Type: 'int64_t'>"), _FakePort("ge")]
            self.outputs = [_FakePort("encoded"), _FakePort("mask")]
        elif name == "flow_decoder":
            self.inputs = [_FakePort("latent"), _FakePort("mask"), _FakePort("ge")]
            self.outputs = [_FakePort("audio")]
        elif name == "prefill":
            self.inputs = [_FakePort("x"), _FakePort("attn_mask", "<Type: 'boolean'>")]
            self.outputs = [
                _FakePort("last_hidden"),
                _FakePort("k_new", "<Type: 'float16'>"),
                _FakePort("v_new", "<Type: 'float16'>"),
            ]
        else:
            raise AssertionError(name)

    def create_infer_request(self):
        return _FakeNumpyInferRequest(self.name, self)


class _FakeOvCore:
    def __init__(self):
        self.available_devices = ["CPU"]
        self.compiled = []

    def set_property(self, props):
        pass

    def get_property(self, dev, prop):
        if prop == "FULL_DEVICE_NAME":
            return "Mock Ryzen CPU"
        raise RuntimeError(prop)

    def compile_model(self, path, device, cfg):
        stem = Path(path).stem
        cm = _FakeNumpyCompiled(stem)
        self.compiled.append((stem, device, dict(cfg)))
        return cm


class TestZeroDepFrontendHelpers(unittest.TestCase):
    def test_wordpiece_tokenizer_chinese_english_numbers_and_punc(self):
        vocab_tokens = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]",
            "早", "上", "好", ",", ".", "!", "hello", "world", "202", "##6",
        ]
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "vocab.txt"
            vp.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")
            tok = ov_frontend.WordPieceTokenizer(vp)
            self.assertEqual(tok.tokenize("早上好, Hello world 2026!"), ["早", "上", "好", ",", "hello", "world", "202", "##6", "!"])
            self.assertEqual(tok.tokenize("早上好…"), ["早", "上", "好", "[UNK]"])
            self.assertEqual(tok.convert_tokens_to_ids(["[CLS]", "早", "[SEP]"]), [2, 4, 3])
            if _HAS_NUMPY:
                enc = tok.encode("早上好.")
                self.assertEqual(enc["input_ids"].tolist(), [[2, 4, 5, 6, 8, 3]])
                self.assertEqual(enc["attention_mask"].tolist(), [[1, 1, 1, 1, 1, 1]])
                self.assertEqual(enc["token_type_ids"].tolist(), [[0, 0, 0, 0, 0, 0]])

    def test_text_segmentation_cut5_and_pre_seg_text(self):
        text = "早上好，今天也要打起精神，一起把接下来的事情做好吧。"
        segs = ov_frontend.pre_seg_text(text, lang="zh", text_split_method="cut5")
        self.assertEqual(segs, ["早上好，今天也要打起精神，", "一起把接下来的事情做好吧。"])
        short_segs = ov_frontend.pre_seg_text("你好", lang="zh", text_split_method="cut5")
        self.assertEqual(short_segs, ["你好。"])
        self.assertEqual(ov_frontend.replace_consecutive_punctuation("你好。。。!!!"), "你好。。。!")

    def test_prepare_ov_frontend_arg_parser(self):
        a1 = prepare_ov_frontend.parse_args(["out_fe", "--ref-out", "out_ref", "--precision", "bf16"])
        self.assertEqual(a1.out_dir, "out_fe")
        self.assertEqual(a1.ref_out, "out_ref")
        self.assertEqual(a1.precision, "bf16")
        a2 = prepare_ov_frontend.parse_args(["--out", "out_fe2"])
        self.assertEqual(a2.out_dir, "out_fe2")
        self.assertIsNone(a2.ref_out)

    def test_verify_frontend_manifest_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            files_sha = {}
            for name in ov_frontend.REQUIRED_FRONTEND_FILES:
                p = d / name
                p.write_bytes(f"data-{name}".encode("utf-8"))
                files_sha[name] = ov_frontend.sha256(p)
            manifest = {
                "graphVersion": ov_frontend.GRAPH_VERSION,
                "validated": True,
                "files": files_sha,
            }
            (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(ov_frontend.verify_frontend_manifest(d)["graphVersion"], ov_frontend.GRAPH_VERSION)

            (d / "vocab.txt").write_bytes(b"corrupted")
            with self.assertRaises(ov_frontend.FrontendCompatibilityError):
                ov_frontend.verify_frontend_manifest(d)

    def test_symbols_v2_contains_expected_zh_and_en_symbols(self):
        for sym in ("_", ",", ".", "!", "?", "UNK", "zh", "a1", "i3", "AH0", "IY1"):
            self.assertIn(sym, ov_frontend.SYMBOL_TO_ID_V2)

    def test_resolve_ov_threads_and_gpt_prefill_device(self):
        for fn in (
            ov_frontend.resolve_ov_threads,
            ov_sovits.resolve_ov_threads,
            ov_gpt_prefill.resolve_ov_threads,
            worker_igpu_native.resolve_ov_threads,
        ):
            self.assertEqual(fn({"threads": 4}), 4)
            self.assertEqual(fn({"threads": 4, "ovThreads": 8}), 8)
            self.assertEqual(fn({"threads": 4, "ovThreads": None}), 4)
            self.assertEqual(fn({}), 4)
        self.assertEqual(worker_igpu_native.resolve_gpt_prefill_device({}), "igpu")
        self.assertEqual(worker_igpu_native.resolve_gpt_prefill_device({"gptPrefillDevice": "cpu"}), "cpu")
        with self.assertRaises(ValueError):
            worker_igpu_native.resolve_gpt_prefill_device({"gptPrefillDevice": "cuda"})

    def test_compact_english_lexicon_matches_full_loader(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            header = "\n".join(f";;; line {i}" for i in range(56)) + "\n"
            (d / "cmudict.rep").write_text(header + "HELLO  HH AH0 L OW1\nWORLD  W ER1 L D\n", encoding="utf-8")
            (d / "cmudict-fast.rep").write_text("AMD EY1 EH1 M D IY1\nHELLO BAD\n", encoding="utf-8")
            (d / "engdict-hot.rep").write_text("WORLD W ER1 L D\nGPU JH IY1 P IY1 Y UW1\n", encoding="utf-8")
            full = ov_frontend._load_english_lexicon(d)
            compact = ov_frontend._load_english_lexicon_compact(d)
            self.assertEqual(set(full.keys()), set(compact.keys()))
            for k, v in full.items():
                self.assertEqual(compact[k].split(" "), v)

    def test_verify_prefill_manifest_validates_sha256_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            onnx_p = d / "prefill.onnx"
            onnx_p.write_bytes(b"mock-prefill-onnx-v1")
            digest = ov_gpt_prefill.sha256(onnx_p)
            manifest = {"validated": True, "prefillFile": "prefill.onnx", "prefillSha256": digest}
            (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            loaded, path = ov_gpt_prefill.verify_prefill_manifest(d)
            self.assertEqual(path, onnx_p)
            self.assertEqual(loaded["prefillSha256"], digest)

            # Also supports prefillOnnxFile / prefillOnnxSha256 naming
            manifest2 = {"validated": True, "prefillOnnxFile": "prefill.onnx", "prefillOnnxSha256": digest}
            (d / "manifest.json").write_text(json.dumps(manifest2), encoding="utf-8")
            _, path2 = ov_gpt_prefill.verify_prefill_manifest(d)
            self.assertEqual(path2, onnx_p)

            # Tampered ONNX rejected
            onnx_p.write_bytes(b"corrupted")
            with self.assertRaises(ov_gpt_prefill.OvGptPrefillError):
                ov_gpt_prefill.verify_prefill_manifest(d)


@unittest.skipUnless(_HAS_NUMPY, "requires numpy")
class TestZeroTorchNativeRuntimePipeline(unittest.TestCase):
    def _build_native_sovits_dir(self, root: Path):
        d = root / "ov-sovits"
        d.mkdir(parents=True)
        models_sha = {}
        for name in ov_sovits.REQUIRED_MODELS:
            p = d / name
            p.write_bytes(f"onnx-{name}".encode("utf-8"))
            models_sha[name] = ov_sovits.sha256(p)
        rng = np.random.default_rng(42)
        aux_path = d / ov_sovits.AUX_FILENAME
        np.savez(
            aux_path,
            vq_embed=rng.standard_normal((1024, 768), dtype=np.float32) * 0.1,
            enc_proj_w=rng.standard_normal((384, 192), dtype=np.float32) * 0.1,
            enc_proj_b=np.zeros((384,), dtype=np.float32),
            enc_out_channels=np.int64(192),
            sampling_rate=np.int64(32000),
            hop_length=np.int64(640),
            upsample_rates=np.array([10, 8, 2, 2, 2], dtype=np.int64),
            semantic_frame_rate_hz=np.int64(25),
        )
        manifest = {
            "identity": {"graphVersion": ov_sovits.GRAPH_VERSION, "flowDecoderMaxFrames": 160},
            "validated": True,
            "models": models_sha,
            "auxFile": ov_sovits.AUX_FILENAME,
            "auxSha256": ov_sovits.sha256(aux_path),
        }
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return d

    def test_ov_sovits_native_pure_numpy_decode_sola_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = self._build_native_sovits_dir(root)
            cfg = {"device": "igpu", "threads": 4, "ovSovitsDevice": "cpu", "ovSovitsPrecision": "bf16"}
            core = _FakeOvCore()
            sov = ov_sovits.OvSovitsNative(d, cfg, ov_core=core)
            self.assertEqual(sov.sampling_rate, 32000)
            self.assertEqual(sov.upsample_rate, 1280)

            codes = np.arange(16, dtype=np.int64).reshape(1, 16)
            phones = np.arange(1, 13, dtype=np.int64)
            ge = np.zeros((1, 1024, 1), dtype=np.float32)
            ge512 = np.zeros((1, 512, 1), dtype=np.float32)

            aud1, lat1, _ = sov.decode_streaming(codes, phones, ge, ge512, rng=np.random.default_rng(7))
            self.assertEqual(aud1.shape, (16 * 2 * 640,))
            self.assertEqual(lat1.shape, (1, 192, 32))
            self.assertEqual(sov.calls, 2)

            # Second chunk with overlap_frames + SOLA merge + PCM16 conversion
            codes2 = np.arange(24, dtype=np.int64).reshape(1, 24)
            aud2, _, _ = sov.decode_streaming(
                codes2,
                phones,
                ge,
                ge512,
                result_length=10,
                overlap_frames=lat1[:, :, -4:],
                rng=np.random.default_rng(8),
            )
            self.assertEqual(aud2.shape, (10 * 2 * 640,))
            merged = sov.sola_merge(aud1, aud2, overlap_size=2560)
            self.assertGreater(merged.shape[0], aud1.shape[0])
            pcm = sov.audio_to_pcm16(merged * 2.0)  # tests peak normalization prevents clipping wrap
            self.assertEqual(pcm.dtype, np.int16)
            self.assertLessEqual(int(np.max(np.abs(pcm))), 32768)

            # Tampered sovits_aux.npz must be rejected
            (d / ov_sovits.AUX_FILENAME).write_bytes(b"tampered")
            with self.assertRaises(ov_sovits.OvCacheCompatibilityError):
                ov_sovits.OvSovitsNative(d, cfg, ov_core=_FakeOvCore())

    def test_polyphase_upsampling_preserves_dynamic_lengths_and_both_boundaries(self):
        try:
            import openvino as ov
            import openvino.opset13 as op
        except ImportError:
            self.skipTest("OpenVINO required for the acoustic graph test")
        from optimize_ov_sovits import replace_upsamplers

        core = ov.Core()
        rng = np.random.default_rng(123)
        for stride, width in ((10, 20), (8, 16), (2, 8), (2, 2)):
            with self.subTest(stride=stride, width=width):
                x = op.parameter([1, 2, -1], np.float32)
                weights = rng.standard_normal((2, 3, width), dtype=np.float32)
                pad = [(width - stride) // 2]
                y = op.convolution_backprop_data(
                    x, op.constant(weights), [stride], pads_begin=pad, pads_end=pad, auto_pad="explicit"
                )
                model = ov.Model([y], [x])
                cfg = {"INFERENCE_PRECISION_HINT": "f32"}
                reference = core.compile_model(model, "CPU", cfg)
                replace_upsamplers(model, [stride])
                optimized = core.compile_model(model, "CPU", cfg)
                for length in (1, 7, 12):
                    samples = rng.standard_normal((1, 2, length), dtype=np.float32)
                    expected = reference([samples])[0]
                    actual = optimized([samples])[0]
                    self.assertEqual(actual.shape, (1, 3, length * stride))
                    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-6)

    def test_load_reference_native_directory_and_direct_file_validation(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "ref"
            d.mkdir()
            npz = d / "reference_native.npz"
            np.savez(
                npz,
                prompt_semantic=np.arange(10, dtype=np.int64),
                ge=np.ones((1, 1024, 1), dtype=np.float32),
                ge512=np.ones((1, 512, 1), dtype=np.float32),
                ref_phones=np.arange(5, dtype=np.int64),
                ref_bert=np.zeros((1024, 5), dtype=np.float32),
                ref_text=np.array("测试参考。"),
                ref_language=np.array("zh"),
            )
            manifest = {
                "graphVersion": ov_frontend.REF_GRAPH_VERSION,
                "validated": True,
                "referenceFile": "reference_native.npz",
                "referenceSha256": ov_frontend.sha256(npz),
            }
            (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            loaded_dir = ov_frontend.load_reference_native(d)
            loaded_file = ov_frontend.load_reference_native(npz)
            self.assertEqual(loaded_dir["ref_text"], "测试参考。")
            self.assertTrue(np.array_equal(loaded_dir["prompt_semantic"], loaded_file["prompt_semantic"]))

            # Tampered npz fails checksum
            npz.write_bytes(b"bad")
            with self.assertRaises(ov_frontend.FrontendCompatibilityError):
                ov_frontend.load_reference_native(d)

    def test_pipeline_overlap_matches_sequential_bit_exact_and_cancels_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            d = self._build_native_sovits_dir(Path(td))
            sov = ov_sovits.OvSovitsNative(
                d, {"device": "igpu", "threads": 4, "ovSovitsDevice": "cpu", "ovSovitsPrecision": "f32"}, ov_core=_FakeOvCore()
            )

            class FakeArRunner:
                def __init__(self, delay_sec=0.0):
                    self.delay_sec = delay_sec
                    self.last_prefill_ms = 12.0

                def generate_streaming(self, *args, check_cancel=None, **kwargs):
                    chunks = [
                        (np.arange(16, dtype=np.int64).reshape(1, 16), False),
                        (np.arange(16, 32, dtype=np.int64).reshape(1, 16), False),
                        (np.arange(32, 40, dtype=np.int64).reshape(1, 8), True),
                    ]
                    for ch, fin in chunks:
                        if check_cancel:
                            check_cancel()
                        if self.delay_sec > 0:
                            time.sleep(self.delay_sec)
                        yield ch, fin

            common = dict(
                sovits=sov,
                all_phones=np.arange(1, 20, dtype=np.int64),
                all_bert=np.zeros((1024, 19), dtype=np.float32),
                sentence_phones=np.arange(1, 10, dtype=np.int64),
                prompt_semantic=np.arange(8, dtype=np.int64),
                ge=np.zeros((1, 1024, 1), dtype=np.float32),
                ge512=np.zeros((1, 512, 1), dtype=np.float32),
                seed=9001,
                top_k=5,
                top_p=0.8,
                temperature=0.7,
                streaming=True,
                fragment_interval=0.1,
            )

            prof_seq = {}
            out_seq = list(worker_igpu_native.synthesize_sentence_streaming(ar_runner=FakeArRunner(), pipeline_overlap=False, profile=prof_seq, **common))
            prof_ovl = {}
            out_ovl = list(worker_igpu_native.synthesize_sentence_streaming(ar_runner=FakeArRunner(delay_sec=0.005), pipeline_overlap=True, profile=prof_ovl, **common))
            prof_def = {}
            out_def = list(
                worker_igpu_native.synthesize_sentence_streaming(
                    ar_runner=FakeArRunner(delay_sec=0.005),
                    pipeline_overlap=True,
                    defer_overlap_after_first_chunk=True,
                    profile=prof_def,
                    **common,
                )
            )

            self.assertEqual(len(out_seq), len(out_ovl))
            self.assertEqual(len(out_seq), len(out_def))
            for (sr1, p1), (sr2, p2), (sr3, p3) in zip(out_seq, out_ovl, out_def):
                self.assertEqual(sr1, sr2)
                self.assertEqual(sr1, sr3)
                self.assertTrue(np.array_equal(p1, p2), "Pipeline overlap must be bit-identical to sequential!")
                self.assertTrue(np.array_equal(p1, p3), "Deferred-first-chunk overlap must be bit-identical to sequential!")

            # Cooperative cancellation stops overlapped producer cleanly
            cancel_evt = threading.Event()

            def check_cancel():
                if cancel_evt.is_set():
                    raise worker_igpu_native.RequestCancelled()

            gen = worker_igpu_native.synthesize_sentence_streaming(
                ar_runner=FakeArRunner(delay_sec=0.02),
                pipeline_overlap=True,
                check_cancel=check_cancel,
                **common,
            )
            first_sr, first_pcm = next(gen)
            self.assertEqual(first_sr, 32000)
            self.assertGreater(first_pcm.size, 0)
            cancel_evt.set()
            with self.assertRaises(worker_igpu_native.RequestCancelled):
                next(gen)
            gen.close()

    def test_ov_gpt_prefill_compiles_with_ov_threads_and_wires_into_streaming(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gpt_dir = root / "ggml-gpt"
            gpt_dir.mkdir()
            onnx_p = gpt_dir / "prefill.onnx"
            onnx_p.write_bytes(b"fake-prefill-onnx")
            manifest = {
                "validated": True,
                "prefillFile": "prefill.onnx",
                "prefillSha256": ov_gpt_prefill.sha256(onnx_p),
            }
            (gpt_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            core = _FakeOvCore()
            cfg = {"threads": 4, "ovThreads": 8, "ovBertPrecision": "bf16"}
            pf = ov_gpt_prefill.OvGptPrefill(gpt_dir, cfg, ov_core=core)
            self.assertEqual(pf.ov_threads, 8)
            self.assertEqual(pf.precision, "bf16")
            self.assertEqual(core.compiled[-1][2]["INFERENCE_NUM_THREADS"], "8")
            self.assertEqual(core.compiled[-1][2]["INFERENCE_PRECISION_HINT"], "bf16")

            pf.warmup(seq_len=8, hidden_dim=16)
            self.assertEqual(pf.calls, 0)

            x2d = np.arange(12 * 16, dtype=np.float32).reshape(12, 16)
            m2d = np.triu(np.ones((12, 12), dtype=np.bool_), k=1)
            lh, k16, v16 = pf(x2d, m2d)
            self.assertEqual(lh.shape, (1, 1, 16))
            self.assertEqual(k16.shape, (24, 1, 12, 16))
            self.assertEqual(k16.dtype, np.float16)
            self.assertEqual(v16.dtype, np.float16)
            self.assertEqual(pf.calls, 1)

            # Also accepts [1, seq, dim] directly (matching ggml_gpt prefill_fn)
            lh2, _, _ = pf(x2d[None, :, :], m2d)
            self.assertTrue(np.array_equal(lh, lh2))
            self.assertEqual(pf.calls, 2)

            # Verify OvSovitsNative also honors ovThreads
            sov_dir = self._build_native_sovits_dir(root)
            sov_core = _FakeOvCore()
            sov = ov_sovits.OvSovitsNative(
                sov_dir,
                {"device": "igpu", "threads": 4, "ovThreads": 8, "ovSovitsDevice": "cpu", "ovSovitsPrecision": "bf16"},
                ov_core=sov_core,
            )
            self.assertEqual(sov.ov_threads, 8)
            for _stem, _dev, ccfg in sov_core.compiled:
                self.assertEqual(ccfg["INFERENCE_NUM_THREADS"], "8")

            # Verify synthesize_sentence_streaming passes prefill_fn to ar_runner.generate_streaming
            seen_prefill = []

            class CapturingArRunner:
                last_prefill_ms = 22.0

                def generate_streaming(self, *args, prefill_fn=None, **kwargs):
                    seen_prefill.append(prefill_fn)
                    if prefill_fn is not None:
                        prefill_fn(x2d[None, :, :], m2d)
                    yield np.arange(16, dtype=np.int64).reshape(1, 16), True

            for ovl in (False, True):
                list(
                    worker_igpu_native.synthesize_sentence_streaming(
                        ar_runner=CapturingArRunner(),
                        sovits=sov,
                        all_phones=np.arange(1, 20, dtype=np.int64),
                        all_bert=np.zeros((1024, 19), dtype=np.float32),
                        sentence_phones=np.arange(1, 10, dtype=np.int64),
                        prompt_semantic=np.arange(8, dtype=np.int64),
                        ge=np.zeros((1, 1024, 1), dtype=np.float32),
                        ge512=np.zeros((1, 512, 1), dtype=np.float32),
                        seed=9001,
                        top_k=5,
                        top_p=0.8,
                        temperature=0.7,
                        streaming=True,
                        pipeline_overlap=ovl,
                        fragment_interval=0.0,
                        prefill_fn=pf,
                    )
                )
            self.assertEqual(seen_prefill, [pf, pf])
            self.assertEqual(pf.calls, 4)
            pf.close()


if __name__ == "__main__":
    unittest.main()
