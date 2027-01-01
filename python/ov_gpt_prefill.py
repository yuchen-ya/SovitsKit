"""MIT. Zero-PyTorch OpenVINO CPU prefill engine for hybrid GPT prefill -> iGPU AR execution.

Compiles a GGSV v2 graph or the original prefill.onnx on the shared ov.Core() and produces
(last_hidden_f32, k_f16, v_f16) for direct KV injection into GgmlArRunner.
"""
import hashlib
import json
import time
from pathlib import Path

import ggml_gpt

PREFILL_ONNX_DEFAULT = "prefill.onnx"
VALID_PREFILL_PRECISIONS = ("bf16", "f32")


class OvGptPrefillError(RuntimeError):
    """Raised when the CPU prefill artifacts are missing or inconsistent."""


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_ov_threads(config):
    raw = config.get("ovThreads")
    if raw is None or raw == "":
        raw = config.get("threads")
    return max(1, int(raw or 4))


def verify_prefill_manifest(directory):
    """Verify the weights used by the CPU prefill graph before compiling."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise OvGptPrefillError(f"Missing or unreadable ggml-gpt manifest for CPU prefill: {exc}") from exc

    if manifest.get("validated") is False:
        raise OvGptPrefillError("ggml-gpt manifest is not validated; rebuild with prepare-ggml-gpt")

    if manifest.get("formatVersion") == ggml_gpt.GGSV_Q8_0_VERSION:
        return ggml_gpt.validate_manifest(directory)

    onnx_name = manifest.get("prefillOnnxFile") or manifest.get("prefillFile") or PREFILL_ONNX_DEFAULT
    onnx_path = directory / onnx_name
    if not onnx_path.is_file():
        raise OvGptPrefillError(
            f"Missing {onnx_name} in {directory}; rebuild with prepare-ggml-gpt to enable gptPrefillDevice='cpu'"
        )

    expected_sha = manifest.get("prefillOnnxSha256") or manifest.get("prefillSha256")
    if not expected_sha:
        raise OvGptPrefillError(
            f"ggml-gpt manifest missing prefillOnnxSha256 for {onnx_name}; rebuild with prepare-ggml-gpt"
        )
    actual_sha = sha256(onnx_path)
    if actual_sha != expected_sha:
        raise OvGptPrefillError(
            f"SHA-256 mismatch for {onnx_name}; rebuild with prepare-ggml-gpt"
        )
    return manifest, onnx_path


def build_q8_prefill(weights_path, dims):
    """Build the post-norm GPT directly from the Q8_0 matrices used by the native decoder."""
    import numpy as np
    import openvino as ov
    import openvino.opset13 as op

    hidden, ffn, heads, layers = (dims[k] for k in ("hiddenDim", "ffnDim", "nHead", "nLayer"))
    eps = dims["normEps"]
    header = ggml_gpt.pack_ggsv_header(
        layers, hidden, heads, ffn, dims["maxLen"], eps, version=ggml_gpt.GGSV_Q8_0_VERSION
    )
    # GGML stores an FP16 scale and 32 signed bytes per block. Keep the int8
    # constants and expose their scales to the CPU plugin without requantizing.
    block = np.dtype([("scale", "<f2"), ("values", "i1", 32)])

    def read_tensor(file, name, size, count):
        if size == 4:
            return op.constant(np.fromfile(file, "<f4", count))
        cols = ffn if name == "w2" else hidden
        rows = count // cols
        data = np.fromfile(file, block, count // 32).reshape(rows, cols // 32)
        values = op.constant(np.ascontiguousarray(data["values"]))
        scales = op.constant(data["scale"][:, :, None].astype(np.float32))
        weights = op.multiply(op.convert(values, "f32"), scales)
        return op.reshape(weights, [rows, cols], False)

    def split_heads(tensor):
        return op.transpose(op.reshape(tensor, [1, -1, heads, hidden // heads], False), [0, 2, 1, 3])

    def linear(x, weight, bias):
        return op.add(op.matmul(x, weight, False, True), bias)

    def norm(x, weight, bias):
        normalized = op.mvn(x, op.constant([-1]), True, eps, "inside_sqrt")
        return op.add(op.multiply(normalized, weight), bias)

    inputs = op.parameter([1, -1, hidden], np.float32, name="x")
    mask = op.parameter([1, 1, -1, -1], np.bool_, name="attn_mask")
    bias = op.select(mask, np.float32(-1e4), np.float32(0))
    x = inputs
    keys, values = [], []
    layout = ggml_gpt.ggsv_f16_layout(hidden, ffn)
    with weights_path.open("rb") as file:
        if file.read(len(header)) != header:
            raise OvGptPrefillError("GGSV v2 header does not match the manifest")
        for index in range(layers):
            layer = {name: read_tensor(file, name, size, count) for name, size, count in layout}
            qkv = linear(x, layer["qkv_w"], layer["qkv_b"])
            q, k, v = op.split(qkv, -1, 3).outputs()
            keys.append(op.convert(k, "f16"))
            values.append(op.convert(v, "f16"))
            # All positions contribute KV, but only the last query feeds the sampler.
            if index == layers - 1:
                x = op.gather(x, [-1], 1)
                q = op.gather(q, [-1], 1)
                bias = op.gather(bias, [-1], 2)
            attn = op.scaled_dot_product_attention(split_heads(q), split_heads(k), split_heads(v), bias)
            flat = op.reshape(op.transpose(attn, [0, 2, 1, 3]), [1, -1, hidden], False)
            residual = op.add(x, linear(flat, layer["out_w"], layer["out_b"]))
            x = norm(residual, layer["norm1_w"], layer["norm1_b"])
            ff = op.relu(linear(x, layer["w1"], layer["b1"]))
            residual = op.add(x, linear(ff, layer["w2"], layer["b2"]))
            x = norm(residual, layer["norm2_w"], layer["norm2_b"])

    outputs = [op.squeeze(x, [1]), op.concat(keys, 0), op.concat(values, 0)]
    for node, name in zip(outputs, ("last_hidden", "k_new", "v_new")):
        node.output(0).get_tensor().set_names({name})
    return ov.Model(outputs, [inputs, mask])


class OvGptPrefill:
    """OpenVINO CPU 24-layer GPT prefill returning (last_hidden_f32, k_f16, v_f16) for iGPU KV injection."""

    def __init__(self, directory, config, ov_core=None):
        self.directory = Path(directory)
        self.manifest, model_path = verify_prefill_manifest(self.directory)

        if ov_core is None:
            import openvino as ov
            ov_core = ov.Core()
            cache_dir = config.get("ovCacheDirectory")
            if not cache_dir and config.get("stateDir"):
                cache_dir = str(Path(config["stateDir"]) / "cache" / "openvino")
            if cache_dir:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                ov_core.set_property({"CACHE_DIR": str(cache_dir)})

        threads = resolve_ov_threads(config)
        raw_prec = config.get("ovGptPrefillPrecision")
        if raw_prec is None or raw_prec == "":
            raw_prec = config.get("ovBertPrecision") or "bf16"
        precision = str(raw_prec).strip().lower()
        if precision == "f16":
            precision = "bf16"
        if precision not in VALID_PREFILL_PRECISIONS:
            raise ValueError(
                f"Unsupported ovGptPrefillPrecision={precision!r}; expected one of {VALID_PREFILL_PRECISIONS}"
            )

        compile_cfg = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": str(threads),
            "INFERENCE_PRECISION_HINT": precision,
        }
        if self.manifest.get("formatVersion") == ggml_gpt.GGSV_Q8_0_VERSION:
            model = build_q8_prefill(model_path, self.manifest["dims"])
            # A cached in-memory graph would store a second copy of all weights.
            compile_cfg["CACHE_DIR"] = ""
            compile_cfg["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = 0
        else:
            model = str(model_path)
        compiled = ov_core.compile_model(model, "CPU", compile_cfg)

        try:
            full_name = str(ov_core.get_property("CPU", "FULL_DEVICE_NAME")).strip()
        except Exception:
            full_name = "CPU"

        self.ov_core = ov_core
        self.compiled = compiled
        self.infer_request = compiled.create_infer_request()
        self.ov_threads = threads
        self.precision = precision
        self.compile_config = dict(compile_cfg)
        self.device_name = full_name

        # Map inputs and outputs by canonical name with safe positional fallback.
        in_names = [inp.any_name for inp in compiled.inputs]
        self._x_name = "x" if "x" in in_names else in_names[0]
        self._mask_name = "attn_mask" if "attn_mask" in in_names else in_names[1]

        out_map = {out.any_name: out for out in compiled.outputs}
        self._out_last_hidden = out_map.get("last_hidden", compiled.outputs[0])
        self._out_k = out_map.get("k_new", compiled.outputs[1])
        self._out_v = out_map.get("v_new", compiled.outputs[2])

        self.calls = 0
        self.last_ms = 0.0
        self.total_ms = 0.0

    def __call__(self, xy_pos_f32, xy_mask_bool):
        import numpy as np

        t0 = time.perf_counter()
        x = np.asarray(xy_pos_f32, dtype=np.float32)
        if x.ndim == 2:
            x = x[None, :, :]
        elif x.ndim != 3 or x.shape[0] != 1:
            raise ValueError(f"Expected xy_pos shape (seq_len, hidden_dim) or (1, seq_len, hidden_dim), got {x.shape}")
        x = np.ascontiguousarray(x, dtype=np.float32)

        mask = np.asarray(xy_mask_bool, dtype=np.bool_)
        if mask.ndim == 2:
            mask = mask[None, None, :, :]
        elif mask.ndim == 3:
            mask = mask[None, :, :, :]
        elif mask.ndim != 4:
            raise ValueError(f"Expected xy_mask_bool ndim in (2, 3, 4), got shape {mask.shape}")
        mask = np.ascontiguousarray(mask, dtype=np.bool_)

        raw = self.infer_request.infer({self._x_name: x, self._mask_name: mask})
        last_hidden = np.ascontiguousarray(raw[self._out_last_hidden], dtype=np.float32)
        k_f16 = np.ascontiguousarray(raw[self._out_k], dtype=np.float16)
        v_f16 = np.ascontiguousarray(raw[self._out_v], dtype=np.float16)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        self.last_ms = elapsed_ms
        self.total_ms += elapsed_ms
        return last_hidden, k_f16, v_f16

    def warmup(self, seq_len=16, hidden_dim=512):
        """Warm dynamic CPU JIT kernels at startup so Request #1 prefill has zero JIT overhead."""
        import numpy as np
        x = np.zeros((seq_len, int(hidden_dim)), dtype=np.float32)
        mask = np.triu(np.ones((seq_len, seq_len), dtype=np.bool_), k=1)
        prev_calls = self.calls
        prev_total = self.total_ms
        self(x, mask)
        self.calls = prev_calls
        self.last_ms = 0.0
        self.total_ms = prev_total

    def close(self):
        self.infer_request = None
        self.compiled = None
        self.ov_core = None
