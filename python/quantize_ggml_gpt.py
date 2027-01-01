"""Convert a validated native F16 GPT bundle to a separate Q8_0 bundle without PyTorch."""
import argparse
import ctypes
import json
from pathlib import Path
import shutil

import ggml_gpt as gpt


GGML_TYPE_Q8_0 = 8  # enum ggml_type in the bundled ggml.h


def convert_weights(src, dst, dims, bin_dir):
    import numpy as np

    layers, hidden, heads, ffn, limit = (dims[k] for k in ("nLayer", "hiddenDim", "nHead", "ffnDim", "maxLen"))
    if not 1 <= layers <= 128 or not 4 <= limit <= 8192 or heads <= 0 or hidden % heads:
        raise ValueError("Invalid GGSV model dimensions for Q8_0 conversion")
    if hidden <= 0 or ffn <= 0 or hidden % 32 or ffn % 32:
        raise ValueError("Q8_0 requires positive matrix widths divisible by 32")
    header_args = (layers, hidden, heads, ffn, limit, dims["normEps"])
    layout = gpt.ggsv_f16_layout(hidden, ffn)
    header = gpt.pack_ggsv_header(*header_args)
    if src.stat().st_size != len(header) + layers * sum(size * count for _, size, count in layout):
        raise ValueError("Unexpected GGSV v1 payload size")

    base = ctypes.CDLL(str(bin_dir / "ggml-base.dll"))
    base.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    base.ggml_row_size.restype = ctypes.c_size_t
    quantize = base.ggml_quantize_chunk
    quantize.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    quantize.restype = ctypes.c_size_t

    with src.open("rb") as source, dst.open("xb") as target:
        if source.read(len(header)) != header:
            raise ValueError("Expected an F16 GGSV v1 header matching the source manifest")
        target.write(gpt.pack_ggsv_header(*header_args, version=gpt.GGSV_Q8_0_VERSION))
        for _ in range(layers):
            for name, size, count in layout:
                data = source.read(size * count)
                if len(data) != size * count:
                    raise ValueError(f"Truncated GGSV tensor {name}")
                if size == 4:  # Keep biases and layer normalization in F32.
                    target.write(data)
                    continue
                width = ffn if name == "w2" else hidden
                rows = count // width
                values = np.frombuffer(data, dtype="<f2").astype(np.float32)
                packed = np.empty(rows * base.ggml_row_size(GGML_TYPE_Q8_0, width), dtype=np.uint8)
                written = quantize(GGML_TYPE_Q8_0, values.ctypes.data, packed.ctypes.data, 0, rows, width, None)
                if written != packed.nbytes:
                    raise RuntimeError(f"Unexpected Q8_0 size for {name}")
                target.write(packed)


def check_inference(src, dst, bin_dir, device):
    """Exercise both prefill and cached single-token decoding on the target backend."""
    import numpy as np

    def run(path):
        engine = gpt.GgmlEngine(path, ggml_bin_dir=bin_dir, engine_dll=bin_dir / gpt.DLL_FILENAME, device_pref=device)
        try:
            rng = np.random.default_rng(9001)
            length = min(32, engine.info["max_len"] - 3)
            x = rng.standard_normal((length + 3, engine.info["hidden_dim"]), dtype=np.float32) * 0.5
            mask = np.triu(np.ones((length, length), dtype=np.bool_), k=1)
            mask[:length // 2, :length // 2] = False
            prompt = engine.prefill_numpy(x[:length], mask)
            return engine.info, [prompt, *(engine.step_numpy(row) for row in x[length:])]
        finally:
            engine.close()

    _, reference = run(src)
    info, result = run(dst)
    checks = [gpt._compute_numeric_check(a, b) for a, b in zip(result, reference)]
    if any(not c["finite"] or c["relativeRmse"] >= 0.05 for c in checks):
        raise RuntimeError(f"Q8_0 numerical check against F16 failed: {checks}")
    return dict(deviceName=info["device_name"], backendName=info["backend_name"],
                memoryBytes=info["total_memory_bytes"], prefill=checks[0], steps=checks[1:])


def convert(source, output, bin_dir, device):
    manifest, src = gpt.validate_manifest(source, require_aux=True)
    if manifest.get("formatVersion") != gpt.GGSV_VERSION or manifest.get("auxFile") != gpt.AUX_FILENAME:
        raise ValueError("Expected a native F16 GGSV v1 bundle from prepare-ggml-gpt")
    output.mkdir(parents=True, exist_ok=False)
    dst = output / gpt.WEIGHTS_FILENAME
    dims = manifest["dims"].copy()
    convert_weights(src, dst, dims, bin_dir)
    validation = check_inference(src, dst, bin_dir, device)
    dims["weightsBytes"] = dst.stat().st_size
    dims.pop("prefillOnnxBytes", None)
    shutil.copyfile(source / gpt.AUX_FILENAME, output / gpt.AUX_FILENAME)
    result = dict(
        graphVersion=gpt.GRAPH_VERSION, formatVersion=gpt.GGSV_Q8_0_VERSION, validated=True,
        weightsFile=gpt.WEIGHTS_FILENAME, weightsSha256=gpt.sha256(dst),
        auxFile=gpt.AUX_FILENAME, auxSha256=manifest["auxSha256"],
        gptCkptSha256=manifest["gptCkptSha256"], dims=dims, validation=validation,
        coverage="Q8_0 transformer matrices, F32 bias and layer norm, F16 KV cache. Validated against GGSV v1.",
    )
    (output / gpt.MANIFEST_FILENAME).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ggml-bin", type=Path, required=True, help="GGML DLL directory with the v2 reader")
    parser.add_argument("--device", choices=["igpu", "cpu"], default="igpu", help="Validation backend")
    args = parser.parse_args()
    report = convert(args.source, args.output, args.ggml_bin.resolve(), args.device)
    print(json.dumps(report["validation"], indent=2))
