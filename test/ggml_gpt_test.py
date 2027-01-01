"""Zero-dependency unit tests for native ggml-vulkan GPT AR engine and GgmlTransformer."""
import array
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import ggml_gpt  # noqa: E402
from ggml_gpt import (  # noqa: E402
    AUX_FILENAME,
    CacheCompatibilityError,
    GRAPH_VERSION,
    GgmlArRunner,
    GgmlEngine,
    GgmlTransformer,
    MANIFEST_FILENAME,
    WEIGHTS_FILENAME,
    build_sine_pe,
    compute_mute_emb_sim_matrix,
    logits_to_probs_numpy,
    pack_ggsv_header,
    resolve_ggml_paths,
    sample_next_token_numpy,
    sha256,
    write_ggsv_from_layer_arrays,
    write_gpt_aux_npz,
)


def _f32_to_f16_bits(val):
    """Pure-Python IEEE-754 float32 -> float16 uint16 conversion (zero external deps)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    sign = (bits >> 16) & 0x8000
    exp = ((bits >> 23) & 0xFF) - 127 + 15
    mant = bits & 0x007FFFFF
    if exp <= 0:
        if exp < -10:
            return sign
        mant = (mant | 0x00800000) >> (1 - exp)
        return sign | ((mant + 0x00001000) >> 13)
    if exp >= 31:
        return sign | 0x7C00
    return sign | (exp << 10) | ((mant + 0x00001000) >> 13)


def _pack_f16_list(vals):
    return struct.pack(f"<{len(vals)}H", *(_f32_to_f16_bits(v) for v in vals))


def _pack_f32_list(vals):
    return struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))


def _make_synthetic_model(n_layer=2, hidden_dim=32, n_head=4, ffn_dim=64, max_len=32, seed=1234):
    rng = random.Random(seed)
    dims = dict(
        nLayer=n_layer,
        hiddenDim=hidden_dim,
        nHead=n_head,
        headDim=hidden_dim // n_head,
        ffnDim=ffn_dim,
        maxLen=max_len,
        normEps=1e-5,
    )
    layers_f32 = []
    layers_raw = []
    scale = 0.08
    for _ in range(n_layer):
        qkv_w = [rng.uniform(-scale, scale) for _ in range(3 * hidden_dim * hidden_dim)]
        qkv_b = [rng.uniform(-scale, scale) for _ in range(3 * hidden_dim)]
        out_w = [rng.uniform(-scale, scale) for _ in range(hidden_dim * hidden_dim)]
        out_b = [rng.uniform(-scale, scale) for _ in range(hidden_dim)]
        norm1_w = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(hidden_dim)]
        norm1_b = [rng.uniform(-0.05, 0.05) for _ in range(hidden_dim)]
        w1 = [rng.uniform(-scale, scale) for _ in range(ffn_dim * hidden_dim)]
        b1 = [rng.uniform(-scale, scale) for _ in range(ffn_dim)]
        w2 = [rng.uniform(-scale, scale) for _ in range(hidden_dim * ffn_dim)]
        b2 = [rng.uniform(-scale, scale) for _ in range(hidden_dim)]
        norm2_w = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(hidden_dim)]
        norm2_b = [rng.uniform(-0.05, 0.05) for _ in range(hidden_dim)]

        layers_f32.append(dict(
            qkv_w=qkv_w, qkv_b=qkv_b, out_w=out_w, out_b=out_b,
            norm1_w=norm1_w, norm1_b=norm1_b,
            w1=w1, b1=b1, w2=w2, b2=b2,
            norm2_w=norm2_w, norm2_b=norm2_b,
        ))
        layers_raw.append(dict(
            qkv_w=_pack_f16_list(qkv_w), qkv_b=_pack_f32_list(qkv_b),
            out_w=_pack_f16_list(out_w), out_b=_pack_f32_list(out_b),
            norm1_w=_pack_f32_list(norm1_w), norm1_b=_pack_f32_list(norm1_b),
            w1=_pack_f16_list(w1), b1=_pack_f32_list(b1),
            w2=_pack_f16_list(w2), b2=_pack_f32_list(b2),
            norm2_w=_pack_f32_list(norm2_w), norm2_b=_pack_f32_list(norm2_b),
        ))
    return dims, layers_f32, layers_raw


def _py_linear(x_rows, w_flat, b_vec, out_dim, in_dim):
    out = []
    for row in x_rows:
        y = [0.0] * out_dim
        for o in range(out_dim):
            off = o * in_dim
            s = b_vec[o]
            for i in range(in_dim):
                s += row[i] * w_flat[off + i]
            y[o] = s
        out.append(y)
    return out


def _py_layer_norm(rows, w, b, eps):
    out = []
    d = len(w)
    for row in rows:
        mean = sum(row) / d
        var = sum((v - mean) ** 2 for v in row) / d
        inv = 1.0 / math.sqrt(var + eps)
        out.append([(row[i] - mean) * inv * w[i] + b[i] for i in range(d)])
    return out


def _py_reference_prefill_and_steps(dims, layers_f32, prefill_x, prefill_mask, step_xs):
    """Exact pure-Python POST-NORM ReLU reference matching minimal_t2s.py."""
    H = dims["hiddenDim"]
    nh = dims["nHead"]
    hd = dims["headDim"]
    ff = dims["ffnDim"]
    eps = dims["normEps"]
    scale = 1.0 / math.sqrt(hd)

    # Prefill
    cur = [list(r) for r in prefill_x]
    seq_len = len(cur)
    k_caches = []
    v_caches = []
    for L in layers_f32:
        qkv = _py_linear(cur, L["qkv_w"], L["qkv_b"], 3 * H, H)
        qs = [r[:H] for r in qkv]
        ks = [r[H : 2 * H] for r in qkv]
        vs = [r[2 * H :] for r in qkv]
        k_caches.append(ks)
        v_caches.append(vs)

        attn_rows = [[0.0] * H for _ in range(seq_len)]
        for h in range(nh):
            h0 = h * hd
            for qi in range(seq_len):
                scores = []
                for ki in range(seq_len):
                    if prefill_mask[qi * seq_len + ki]:
                        scores.append(-1e30)
                    else:
                        dot = sum(qs[qi][h0 + d] * ks[ki][h0 + d] for d in range(hd))
                        scores.append(dot * scale)
                m = max(scores)
                exps = [0.0 if s <= -1e29 else math.exp(s - m) for s in scores]
                denom = sum(exps)
                for d in range(hd):
                    attn_rows[qi][h0 + d] = sum(exps[ki] * vs[ki][h0 + d] for ki in range(seq_len)) / denom

        proj = _py_linear(attn_rows, L["out_w"], L["out_b"], H, H)
        cur = [[cur[t][i] + proj[t][i] for i in range(H)] for t in range(seq_len)]
        cur = _py_layer_norm(cur, L["norm1_w"], L["norm1_b"], eps)
        mlp = _py_linear(cur, L["w1"], L["b1"], ff, H)
        mlp = [[v if v > 0.0 else 0.0 for v in row] for row in mlp]
        mlp = _py_linear(mlp, L["w2"], L["b2"], H, ff)
        cur = [[cur[t][i] + mlp[t][i] for i in range(H)] for t in range(seq_len)]
        cur = _py_layer_norm(cur, L["norm2_w"], L["norm2_b"], eps)
    pre_out = [v for row in cur for v in row]

    # Decode steps
    step_outs = []
    for sx in step_xs:
        cur = [list(sx)]
        for li, L in enumerate(layers_f32):
            qkv = _py_linear(cur, L["qkv_w"], L["qkv_b"], 3 * H, H)[0]
            q = qkv[:H]
            k_caches[li].append(qkv[H : 2 * H])
            v_caches[li].append(qkv[2 * H :])
            ks = k_caches[li]
            vs = v_caches[li]
            n_kv = len(ks)
            attn_row = [0.0] * H
            for h in range(nh):
                h0 = h * hd
                scores = [sum(q[h0 + d] * ks[ki][h0 + d] for d in range(hd)) * scale for ki in range(n_kv)]
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                denom = sum(exps)
                for d in range(hd):
                    attn_row[h0 + d] = sum(exps[ki] * vs[ki][h0 + d] for ki in range(n_kv)) / denom
            proj = _py_linear([attn_row], L["out_w"], L["out_b"], H, H)[0]
            cur = [[cur[0][i] + proj[i] for i in range(H)]]
            cur = _py_layer_norm(cur, L["norm1_w"], L["norm1_b"], eps)
            mlp = _py_linear(cur, L["w1"], L["b1"], ff, H)
            mlp = [[v if v > 0.0 else 0.0 for v in row] for row in mlp]
            mlp = _py_linear(mlp, L["w2"], L["b2"], H, ff)
            cur = [[cur[0][i] + mlp[0][i] for i in range(H)]]
            cur = _py_layer_norm(cur, L["norm2_w"], L["norm2_b"], eps)
        step_outs.append(cur[0])
    return pre_out, step_outs


def _rel_rmse(actual, expected):
    assert len(actual) == len(expected)
    for v in actual:
        if not math.isfinite(v):
            return float("inf")
    num = math.sqrt(sum((a - b) ** 2 for a, b in zip(actual, expected)) / len(actual))
    den = max(math.sqrt(sum(b * b for b in expected) / len(expected)), 1e-6)
    return num / den


class _FakeTensor:
    """Minimal tensor stand-in for zero-dep contract tests (no torch/numpy needed)."""

    def __init__(self, shape, fill=0.0):
        self.shape = tuple(shape)
        self.fill = fill


class _MockEngine:
    def __init__(self, n_layer=2, hidden_dim=8, max_len=16):
        self.info = dict(
            device_name="Mock AMD Radeon(TM) Graphics",
            backend_name="Vulkan1",
            n_layer=n_layer,
            hidden_dim=hidden_dim,
            n_head=2,
            head_dim=hidden_dim // 2,
            ffn_dim=hidden_dim * 4,
            max_len=max_len,
            cur_len=0,
            using_flash_attn=True,
            weights_bytes=1024,
            kv_bytes=512,
            compute_bytes=256,
            total_memory_bytes=1792,
        )
        self.closed = False
        self.prefills = 0
        self.steps = 0
        self.resets = 0
        self.kv_reads = 0

    def prefill_numpy(self, x_np, mask_u8):
        self.prefills += 1
        return x_np

    def step_numpy(self, x_np, out_buf=None):
        self.steps += 1
        return x_np

    def get_kv_f16_numpy(self, n_kv):
        self.kv_reads += 1
        return [[0] * n_kv for _ in range(self.info["n_layer"])], [[0] * n_kv for _ in range(self.info["n_layer"])]

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


class _MockFallback:
    def __init__(self):
        self.prompt_calls = []
        self.step_calls = []

    def process_prompt(self, x, attn_mask, padding_mask=None, *args):
        self.prompt_calls.append((x.shape, padding_mask is not None))
        return x, ["fb_k"], ["fb_v"]

    def decode_next_token(self, x, k, v, *args, **kwargs):
        self.step_calls.append((x.shape, len(k), len(v)))
        return x, k, v


class GgmlGptManifestAndContractTest(unittest.TestCase):
    def _create_valid_dir(self, tmpdir, gpt_ckpt_path=None):
        d = Path(tmpdir) / "ggml_dir"
        d.mkdir(parents=True, exist_ok=True)
        weights = d / WEIGHTS_FILENAME
        weights.write_bytes(pack_ggsv_header(2, 8, 2, 32, 16) + b"\x00" * 64)
        manifest = dict(
            graphVersion=GRAPH_VERSION,
            formatVersion=1,
            validated=True,
            weightsFile=WEIGHTS_FILENAME,
            weightsSha256=sha256(weights),
            gptCkptSha256=sha256(gpt_ckpt_path) if gpt_ckpt_path else "0" * 64,
            dims=dict(nLayer=2, hiddenDim=8, nHead=2, headDim=4, ffnDim=32, maxLen=16, normEps=1e-5),
        )
        (d / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
        return d, weights

    def test_manifest_validation_rejects_missing_tampered_and_version_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "fake.ckpt"
            ckpt.write_bytes(b"fake-checkpoint-bytes")
            d, weights = self._create_valid_dir(tmp, ckpt)
            cfg = {"models": {"gpt": str(ckpt)}}

            # Valid passes
            manifest, wp = ggml_gpt.validate_manifest(d, cfg)
            self.assertEqual(manifest["graphVersion"], GRAPH_VERSION)
            self.assertEqual(wp, weights)

            # Wrong graphVersion fails
            mpath = d / MANIFEST_FILENAME
            bad = json.loads(mpath.read_text(encoding="utf-8"))
            bad["graphVersion"] = "ggml-gpt-v999"
            mpath.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(CacheCompatibilityError):
                ggml_gpt.validate_manifest(d, cfg)

            # validated=False fails
            bad["graphVersion"] = GRAPH_VERSION
            bad["validated"] = False
            mpath.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(CacheCompatibilityError):
                ggml_gpt.validate_manifest(d, cfg)

            # Restore valid, then tamper weights.ggsv
            bad["validated"] = True
            mpath.write_text(json.dumps(bad), encoding="utf-8")
            weights.write_bytes(weights.read_bytes() + b"\x01")
            with self.assertRaises(CacheCompatibilityError):
                ggml_gpt.validate_manifest(d, cfg)

            # Restore weights, then tamper gpt.ckpt
            d2, _ = self._create_valid_dir(Path(tmp) / "sub", ckpt)
            ckpt.write_bytes(b"mutated-checkpoint-bytes")
            with self.assertRaises(CacheCompatibilityError):
                ggml_gpt.validate_manifest(d2, cfg)

            # Missing manifest fails
            with self.assertRaises(CacheCompatibilityError):
                ggml_gpt.validate_manifest(Path(tmp) / "nonexistent", cfg)

    def test_transformer_fallback_contract_and_attributes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, _ = self._create_valid_dir(tmp)
            mock_eng = _MockEngine(n_layer=2, hidden_dim=8, max_len=16)
            fb = _MockFallback()
            tr = GgmlTransformer(d, {}, fallback=fb, _engine=mock_eng)

            # Required attributes
            self.assertEqual(tr.prefill_calls, 0)
            self.assertEqual(tr.step_calls, 0)
            self.assertEqual(tr.fallback_calls, 0)
            self.assertEqual(tr.device_name, "Mock AMD Radeon(TM) Graphics")
            self.assertEqual(tr.backend_name, "Vulkan1")
            self.assertEqual(tr.memory_bytes, 1792)

            # Out-of-range batch != 1 falls back cleanly
            _, k, v = tr.process_prompt(_FakeTensor((2, 4, 8)), None)
            self.assertEqual(tr.fallback_calls, 1)
            self.assertEqual(k, ["fb_k"])
            self.assertEqual(len(fb.prompt_calls), 1)

            # Out-of-range seq_len >= max_len falls back cleanly
            tr.process_prompt(_FakeTensor((1, 16, 8)), None)
            self.assertEqual(tr.fallback_calls, 2)

            # Non-None padding_mask falls back cleanly
            tr.process_prompt(_FakeTensor((1, 4, 8)), None, padding_mask=_FakeTensor((1, 4)))
            self.assertEqual(tr.fallback_calls, 3)

            # Step when inactive falls back cleanly
            tr.decode_next_token(_FakeTensor((1, 1, 8)), ["k0"], ["v0"])
            self.assertEqual(tr.fallback_calls, 4)
            self.assertEqual(len(fb.step_calls), 1)

            # Step hitting length >= max_len reads KV back and falls back cleanly
            tr.active = True
            tr.length = 16
            tr.decode_next_token(_FakeTensor((1, 1, 8)), [None, None], [None, None])
            self.assertEqual(mock_eng.kv_reads, 1)
            self.assertFalse(tr.active)
            self.assertEqual(tr.fallback_calls, 5)

            # Released fallback (RSS slimming) raises clear RuntimeError on out-of-range
            tr.fallback = None
            with self.assertRaises(RuntimeError):
                tr.process_prompt(_FakeTensor((2, 4, 8)), None)

            # close() is idempotent
            tr.close()
            self.assertTrue(mock_eng.closed)
            tr.close()

    def test_q8_cpu_prefill_can_resume_native_decode_without_onnx(self):
        engine_dll, bin_dir = resolve_ggml_paths()
        if engine_dll is None or bin_dir is None:
            self.skipTest("GGML runtime not installed")
        try:
            import numpy as np
            import openvino
        except ImportError:
            self.skipTest("OpenVINO and NumPy required for shared-weight prefill")
        from quantize_ggml_gpt import convert_weights
        from ov_gpt_prefill import OvGptPrefill

        dims, _, layers = _make_synthetic_model()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            original = directory / "original.ggsv"
            packed = directory / WEIGHTS_FILENAME
            write_ggsv_from_layer_arrays(original, layers, dims)
            convert_weights(original, packed, dims, bin_dir)
            self.assertLess(packed.stat().st_size, original.stat().st_size)
            manifest = dict(graphVersion=GRAPH_VERSION, formatVersion=2, validated=True,
                            dims=dims, weightsSha256=ggml_gpt.sha256(packed))
            (directory / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
            prefill = OvGptPrefill(directory, {"ovGptPrefillPrecision": "f32"})
            engine = GgmlEngine(packed, ggml_bin_dir=bin_dir, engine_dll=engine_dll, device_pref="cpu")
            try:
                rng = np.random.default_rng(42)
                for length in (6, 11):
                    x = rng.standard_normal((length + 1, dims["hiddenDim"]), dtype=np.float32)
                    mask = np.triu(np.ones((length, length), dtype=bool), 1)
                    mask[:3, :3] = False
                    expected = engine.prefill_last_numpy(x[:-1], mask)
                    next_step = engine.step_numpy(x[-1])
                    last, keys, values = prefill(x[:-1], mask)
                    self.assertEqual(keys.shape, (dims["nLayer"], length, dims["hiddenDim"]))
                    self.assertEqual(values.shape, keys.shape)
                    np.testing.assert_allclose(last[0], expected, atol=0.02)
                    engine.set_kv_f16_numpy(keys, values)
                    np.testing.assert_allclose(engine.step_numpy(x[-1]), next_step, atol=0.02)
            finally:
                engine.close()
                prefill.close()

    def test_native_engine_synthetic_parity_and_device_guards(self):
        engine_dll, ggml_bin_dir = resolve_ggml_paths()
        if engine_dll is None or ggml_bin_dir is None:
            self.skipTest("Native sovitskit_ggml_gpt.dll or ggml runtime DLLs not built/present")

        dims, layers_f32, layers_raw = _make_synthetic_model(
            n_layer=2, hidden_dim=32, n_head=4, ffn_dim=64, max_len=32, seed=42
        )
        rng = random.Random(99)
        seq_len = 6
        text_len = 3
        prefill_x = [[rng.uniform(-0.5, 0.5) for _ in range(dims["hiddenDim"])] for _ in range(seq_len)]
        # Bidirectional over text [0..2], causal over audio [3..5]
        mask = [0] * (seq_len * seq_len)
        for q in range(seq_len):
            for k in range(seq_len):
                if q < text_len and k >= text_len:
                    mask[q * seq_len + k] = 1
                elif q >= text_len and k > q:
                    mask[q * seq_len + k] = 1
        step_xs = [[rng.uniform(-0.5, 0.5) for _ in range(dims["hiddenDim"])] for _ in range(3)]
        ref_pre, ref_steps = _py_reference_prefill_and_steps(dims, layers_f32, prefill_x, mask, step_xs)

        with tempfile.TemporaryDirectory() as tmp:
            wpath = Path(tmp) / WEIGHTS_FILENAME
            write_ggsv_from_layer_arrays(wpath, layers_raw, dims)

            # Unsupported device_pref MUST fail cleanly (never silently pick dGPU)
            with self.assertRaises(RuntimeError):
                GgmlEngine(wpath, ggml_bin_dir=ggml_bin_dir, engine_dll=engine_dll, device_pref="cuda")

            # Test CPU backend (and iGPU if available) using pure stdlib ctypes buffers!
            backends_to_test = ["cpu"]
            try:
                probe = GgmlEngine(wpath, ggml_bin_dir=ggml_bin_dir, engine_dll=engine_dll, device_pref="igpu")
                probe.close()
                backends_to_test.append("igpu")
            except RuntimeError:
                pass

            for dev_pref in backends_to_test:
                eng = GgmlEngine(
                    wpath,
                    ggml_bin_dir=ggml_bin_dir,
                    engine_dll=engine_dll,
                    device_pref=dev_pref,
                    n_threads=2,
                )
                try:
                    info = eng.get_info()
                    self.assertEqual(info["n_layer"], dims["nLayer"])
                    self.assertEqual(info["hidden_dim"], dims["hiddenDim"])
                    self.assertEqual(info["n_head"], dims["nHead"])
                    self.assertEqual(info["head_dim"], dims["headDim"])
                    if dev_pref == "igpu":
                        dev_upper = info["device_name"].upper()
                        self.assertNotIn("NVIDIA", dev_upper)
                        self.assertNotIn("RTX", dev_upper)

                    # Prefill using pure ctypes buffers (no numpy required)
                    flat_pre = [v for row in prefill_x for v in row]
                    in_buf = (ctypes.c_float * len(flat_pre))(*flat_pre)
                    mask_buf = (ctypes.c_uint8 * len(mask))(*mask)
                    out_buf = (ctypes.c_float * len(flat_pre))()
                    eng.prefill_ptr(in_buf, seq_len, mask_buf, out_buf)
                    pre_err = _rel_rmse(list(out_buf), ref_pre)
                    self.assertLess(pre_err, 0.01, f"{dev_pref} prefill relRmse too high: {pre_err}")
                    self.assertEqual(eng.get_info()["cur_len"], seq_len)

                    # 3 sequential decode steps
                    for idx, (sx, ref_s) in enumerate(zip(step_xs, ref_steps)):
                        s_in = (ctypes.c_float * len(sx))(*sx)
                        s_out = (ctypes.c_float * len(sx))()
                        eng.step_ptr(s_in, s_out)
                        s_err = _rel_rmse(list(s_out), ref_s)
                        self.assertLess(s_err, 0.01, f"{dev_pref} step[{idx}] relRmse too high: {s_err}")
                    self.assertEqual(eng.get_info()["cur_len"], seq_len + 3)

                    # KV get/set roundtrip + reset
                    n_kv = seq_len + 3
                    kv_count = dims["nLayer"] * n_kv * dims["hiddenDim"]
                    k_buf = (ctypes.c_uint16 * kv_count)()
                    v_buf = (ctypes.c_uint16 * kv_count)()
                    eng.get_kv_f16_ptr(k_buf, v_buf, n_kv)
                    eng.reset()
                    self.assertEqual(eng.get_info()["cur_len"], 0)
                    eng.set_kv_f16_ptr(k_buf, v_buf, n_kv)
                    self.assertEqual(eng.get_info()["cur_len"], n_kv)

                    # Round 4: prefill_last, fused ar_predict_w + step_logits + C++ decode_chunk + cancel
                    last_buf = (ctypes.c_float * dims["hiddenDim"])()
                    rc = eng._lib.gsv_gpt_prefill_last(eng._handle, in_buf, seq_len, mask_buf, last_buf)
                    self.assertEqual(rc, 0)
                    last_expected = list(out_buf)[(seq_len - 1) * dims["hiddenDim"] :]
                    self.assertLess(_rel_rmse(list(last_buf), last_expected), 1e-5)

                    # Exercise 2-length prefill LRU (seq_len vs seq_len - 1)
                    in_buf_short = (ctypes.c_float * ((seq_len - 1) * dims["hiddenDim"]))(*flat_pre[: (seq_len - 1) * dims["hiddenDim"]])
                    rc = eng._lib.gsv_gpt_prefill_last(eng._handle, in_buf_short, seq_len - 1, None, last_buf)
                    self.assertEqual(rc, 0)
                    rc = eng._lib.gsv_gpt_prefill_last(eng._handle, in_buf, seq_len, mask_buf, last_buf)
                    self.assertEqual(rc, 0)
                    self.assertLess(_rel_rmse(list(last_buf), last_expected), 1e-5)

                    # Load synthetic AR aux and test C++ decode_chunk + cancel flag
                    vocab = 16
                    H = dims["hiddenDim"]
                    pw = (ctypes.c_float * (vocab * H))(*[0.05 * ((i % 7) - 3) for i in range(vocab * H)])
                    ae = (ctypes.c_float * (vocab * H))(*[0.05 * ((i % 5) - 2) for i in range(vocab * H)])
                    aux_struct = ggml_gpt._ArAuxParams(
                        ar_predict_w_f32=pw,
                        ar_audio_emb_f32=ae,
                        mute_emb_sim_matrix_f32=None,
                        ar_audio_pos_alpha=1.0,
                        vocab_size=vocab,
                        eos_id=vocab - 1,
                    )
                    self.assertEqual(eng._lib.gsv_gpt_load_ar_aux(eng._handle, ctypes.byref(aux_struct)), 0)

                    # Fused step_logits must match step_hidden @ ar_predict_w^T
                    logits_buf = (ctypes.c_float * vocab)()
                    s_in0 = (ctypes.c_float * H)(*step_xs[0])
                    self.assertEqual(eng._lib.gsv_gpt_step_logits(eng._handle, s_in0, logits_buf), 0)
                    ref_logits0 = [
                        sum(pw[v * H + d] * ref_steps[0][d] for d in range(H))
                        for v in range(vocab)
                    ]
                    self.assertLess(_rel_rmse(list(logits_buf), ref_logits0), 0.01)

                    # Native C++ decode_chunk determinism + cancel_flag
                    self.assertEqual(eng._lib.gsv_gpt_prefill_last(eng._handle, in_buf, seq_len, mask_buf, last_buf), 0)
                    sp = ggml_gpt._ArSessionParams(
                        seed=9001, top_k=5, top_p=0.9, temperature=0.8, repetition_penalty=1.1,
                        chunk_length=4, chunk_split_threshold=0.0, use_mute_split=0, streaming=1, early_stop_num=10,
                    )
                    prompt_toks = (ctypes.c_int64 * 2)(1, 2)
                    self.assertEqual(eng._lib.gsv_gpt_ar_begin(eng._handle, last_buf, prompt_toks, 2, ctypes.byref(sp), None), 0)
                    toks_out = (ctypes.c_int64 * 32)()
                    res = ggml_gpt._DecodeChunkResult()
                    self.assertEqual(
                        eng._lib.gsv_gpt_decode_chunk(eng._handle, toks_out, 32, None, ggml_gpt._CANCEL_CB_TYPE(), None, ctypes.byref(res)),
                        0,
                    )
                    self.assertEqual(res.n_tokens, 4)
                    self.assertEqual(res.is_final, 0)
                    first_chunk = list(toks_out)[:4]

                    # Repeat with same seed -> identical chunk
                    self.assertEqual(eng._lib.gsv_gpt_prefill_last(eng._handle, in_buf, seq_len, mask_buf, last_buf), 0)
                    self.assertEqual(eng._lib.gsv_gpt_ar_begin(eng._handle, last_buf, prompt_toks, 2, ctypes.byref(sp), None), 0)
                    self.assertEqual(
                        eng._lib.gsv_gpt_decode_chunk(eng._handle, toks_out, 32, None, ggml_gpt._CANCEL_CB_TYPE(), None, ctypes.byref(res)),
                        0,
                    )
                    self.assertEqual(list(toks_out)[:4], first_chunk)

                    # Cancel flag aborts cleanly with GSV_GPT_ERR_CANCELLED
                    cflag = ctypes.c_int32(1)
                    rc_c = eng._lib.gsv_gpt_decode_chunk(
                        eng._handle, toks_out, 32, ctypes.byref(cflag), ggml_gpt._CANCEL_CB_TYPE(), None, ctypes.byref(res)
                    )
                    self.assertEqual(rc_c, ggml_gpt.GSV_GPT_ERR_CANCELLED)
                    self.assertEqual(res.cancelled, 1)
                finally:
                    eng.close()

    def test_ar_runner_pure_numpy_streaming_cancel_and_aux_manifest(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in this Python interpreter")

        # Verify importing ggml_gpt & running GgmlArRunner never pulls in torch
        had_torch = "torch" in sys.modules

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ggml_ar"
            d.mkdir(parents=True, exist_ok=True)
            weights = d / WEIGHTS_FILENAME
            weights.write_bytes(pack_ggsv_header(2, 8, 2, 32, 64) + b"\x00" * 64)

            rng = np.random.default_rng(7)
            vocab = 32
            pvocab = 16
            H = 8
            bert_dim = 12
            aux = dict(
                bert_proj_w=rng.standard_normal((H, bert_dim)).astype(np.float32) * 0.1,
                bert_proj_b=np.zeros((H,), dtype=np.float32),
                ar_text_emb=rng.standard_normal((pvocab, H)).astype(np.float32) * 0.1,
                ar_text_pos_alpha=np.float32(1.5),
                ar_audio_emb=rng.standard_normal((vocab, H)).astype(np.float32) * 0.1,
                ar_audio_pos_alpha=np.float32(1.2),
                ar_predict_w=rng.standard_normal((vocab, H)).astype(np.float32) * 0.1,
                eos=vocab - 1,
                max_sec=10,
                vocab_size=vocab,
                phoneme_vocab_size=pvocab,
            )
            # Make token 4 the "mute" token with high similarity to itself
            sim = np.full((vocab,), -0.5, dtype=np.float32)
            sim[4] = 0.9
            aux["mute_emb_sim_matrix"] = sim

            aux_path = d / AUX_FILENAME
            write_gpt_aux_npz(aux_path, aux)

            manifest = dict(
                graphVersion=GRAPH_VERSION,
                formatVersion=1,
                validated=True,
                weightsFile=WEIGHTS_FILENAME,
                weightsSha256=sha256(weights),
                auxFile=AUX_FILENAME,
                auxSha256=sha256(aux_path),
                dims=dict(nLayer=2, hiddenDim=H, nHead=2, headDim=4, ffnDim=32, maxLen=64, normEps=1e-5),
            )
            (d / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")

            # Tampered aux file must fail strict validation
            orig_aux = aux_path.read_bytes()
            aux_path.write_bytes(orig_aux + b"\x00")
            with self.assertRaises(CacheCompatibilityError):
                GgmlArRunner(d, {}, _engine=_MockEngine(n_layer=2, hidden_dim=H, max_len=64))
            aux_path.write_bytes(orig_aux)

            # Deterministic mock engine returning fixed-norm hidden vectors
            class _DetEngine(_MockEngine):
                def prefill_numpy(self, x_np, mask_u8):
                    self.prefills += 1
                    return np.asarray(x_np, dtype=np.float32).copy()

                def step_numpy(self, x_np, out_buf=None):
                    self.steps += 1
                    out = np.asarray(x_np, dtype=np.float32).reshape(-1) * 0.5
                    if out_buf is not None:
                        out_buf[:] = out
                        return out_buf
                    return out

            runner = GgmlArRunner(d, {}, _engine=_DetEngine(n_layer=2, hidden_dim=H, max_len=64))
            self.assertEqual(runner.eos, vocab - 1)
            self.assertEqual(runner.vocab_size, vocab)
            self.assertEqual(runner.device_name, "Mock AMD Radeon(TM) Graphics")

            # Verify SinePositionalEmbedding and sampling utilities
            pe = build_sine_pe(10, H)
            self.assertEqual(pe.shape, (10, H))
            self.assertAlmostEqual(float(pe[0, 0]), 0.0, places=6)
            self.assertAlmostEqual(float(pe[0, 1]), 1.0, places=6)

            probs = logits_to_probs_numpy(
                np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                previous_tokens_1d=np.array([3], dtype=np.int64),
                temperature=0.7, top_k=2, top_p=0.9, repetition_penalty=1.35,
            )
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
            tok1, _ = sample_next_token_numpy(
                np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                rng=np.random.default_rng(123),
                top_k=3, top_p=0.9, temperature=0.8,
            )
            tok2, _ = sample_next_token_numpy(
                np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                rng=np.random.default_rng(123),
                top_k=3, top_p=0.9, temperature=0.8,
            )
            self.assertEqual(tok1, tok2)

            # Streaming determinism + shape checks (accepts [T] and [1024, T] or [1, T])
            pids = np.array([1, 2, 3, 4], dtype=np.int64)
            bert = rng.standard_normal((bert_dim, 4)).astype(np.float32)
            prompt = np.array([0, 1, 2], dtype=np.int64)

            out_a = list(runner.generate_streaming(
                pids, bert, prompt, seed=9001, top_k=5, top_p=0.8, temperature=0.7,
                chunk_length=6, fixed_length_chunk=True, early_stop_num=20,
            ))
            out_b = list(runner.generate_streaming(
                pids.reshape(1, -1), bert.reshape(1, bert_dim, 4), prompt.reshape(1, -1),
                seed=9001, top_k=5, top_p=0.8, temperature=0.7,
                chunk_length=6, fixed_length_chunk=True, early_stop_num=20,
            ))
            self.assertTrue(len(out_a) >= 2)
            self.assertTrue(out_a[-1][1])
            self.assertFalse(out_a[0][1])
            cat_a = np.concatenate([c for c, _ in out_a if c is not None], axis=-1)
            cat_b = np.concatenate([c for c, _ in out_b if c is not None], axis=-1)
            self.assertTrue(np.array_equal(cat_a, cat_b))
            self.assertEqual(cat_a.ndim, 2)
            self.assertEqual(cat_a.shape[0], 1)

            # prefill_fn hook delegates prefill & injects KV cleanly
            prefill_hook_calls = []
            def _fake_prefill_fn(xy_pos, xy_mask):
                prefill_hook_calls.append((xy_pos.shape, xy_mask.shape))
                s = xy_pos.shape[0]
                return xy_pos[-1], np.zeros((2, s, H), dtype=np.float16), np.zeros((2, s, H), dtype=np.float16)

            out_hyb = list(runner.generate_streaming(
                pids, bert, prompt, seed=9001, top_k=5, top_p=0.8, temperature=0.7,
                chunk_length=6, fixed_length_chunk=True, early_stop_num=20, prefill_fn=_fake_prefill_fn,
            ))
            self.assertEqual(len(prefill_hook_calls), 1)
            self.assertEqual(prefill_hook_calls[0], ((7, H), (7, 7)))
            cat_hyb = np.concatenate([c for c, _ in out_hyb if c is not None], axis=-1)
            self.assertTrue(np.array_equal(cat_a, cat_hyb))

            # Cancellation stops immediately
            calls = [0]
            def _cancel_after_3():
                calls[0] += 1
                return calls[0] > 3

            cancelled = list(runner.generate_streaming(
                pids, bert, prompt, seed=9001, chunk_length=6, fixed_length_chunk=True,
                early_stop_num=30, check_cancel=_cancel_after_3,
            ))
            self.assertEqual(cancelled, [])

            # Mute sim helper parity
            sim_check = compute_mute_emb_sim_matrix(aux["ar_audio_emb"], mute_token_id=4)
            self.assertAlmostEqual(float(sim_check[4]), 1.0, places=5)

            runner.close()
            if not had_torch:
                self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
