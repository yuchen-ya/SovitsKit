"""Prepare a validated native ggml-vulkan GPT-SoVITS AR transformer directory. Input is a config JSON line."""
import contextlib
import json
import os
from pathlib import Path
import sys

# Ensure prepare runs CPU/iGPU-only and never touches discrete CUDA GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise RuntimeError("Usage: prepare_ggml_gpt.py <output_dir>")

    config = json.loads(sys.stdin.readline())
    out = Path(argv[0]).resolve()
    if out.exists():
        raise RuntimeError("Refusing existing GGML GPT output directory")
    start_marker = out.with_suffix(".start.json")
    if start_marker.exists():
        raise RuntimeError("Refusing existing GGML GPT preparation marker")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(start_marker, "x", encoding="utf8") as f:
        json.dump(dict(runtime=dict(pid=os.getpid(), executable=sys.executable)), f)

    py_dir = str(Path(__file__).resolve().parent)
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)

    with contextlib.redirect_stdout(sys.stderr):
        from ggml_gpt import prepare, DEFAULT_MAX_LEN
        max_len = int(config.get("ggmlMaxLen") or DEFAULT_MAX_LEN)
        report = prepare(config, out, validate=True, max_len=max_len)

    report["runtime"] = dict(pid=os.getpid(), executable=sys.executable)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
