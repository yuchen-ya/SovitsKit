"""Prepare private, validated OpenVINO SoVITS acoustic encoder and fused flow-decoder ONNX artifacts.

CPU-only (no CUDA required). Reads config JSON from stdin and writes validated artifacts into the output directory.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Prepare validated OpenVINO SoVITS ONNX models on CPU.")
    parser.add_argument("out_dir", help="New output directory for encoder.onnx, flow_decoder.onnx, and manifest.json")
    parser.add_argument("legacy_capture", nargs="?", default=None, help="Optional legacy positional capture .pt path")
    parser.add_argument("--capture", default=None, help="Optional captured SoVITS tensor .pt file for calibration")
    parser.add_argument(
        "--from-onnx",
        dest="from_onnx",
        default=None,
        help="Optional directory containing existing encoder.onnx and flow_decoder.onnx to import and validate",
    )
    parser.add_argument(
        "--precision",
        choices=["f32", "bf16"],
        default=None,
        help="OpenVINO validation precision (defaults to config.ovSovitsPrecision or f32)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    config = json.loads(sys.stdin.readline())
    out = Path(args.out_dir).resolve()
    capture_arg = args.capture or args.legacy_capture
    capture = str(Path(capture_arg).resolve()) if capture_arg else None
    from_onnx = str(Path(args.from_onnx).resolve()) if args.from_onnx else None

    if out.exists():
        raise RuntimeError("Refusing existing SoVITS engine directory")
    if any(p.exists() for p in [out, out.with_suffix(".onnx"), out.with_suffix(".json"), out.with_suffix(".start.json")]):
        raise RuntimeError("Refusing existing engine, ONNX, manifest or preparation marker")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".start.json"), "x", encoding="utf8") as f:
        json.dump(dict(runtime=dict(pid=os.getpid(), executable=sys.executable)), f)

    os.chdir(config["source"])
    sys.path[:0] = [config["source"], str(Path(config["source"]) / "GPT_SoVITS")]
    with contextlib.redirect_stdout(sys.stderr):
        from ov_sovits import prepare
        report = prepare(config, str(out), capture=capture, from_onnx=from_onnx, precision=args.precision)
    report["runtime"] = dict(pid=os.getpid(), executable=sys.executable)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
