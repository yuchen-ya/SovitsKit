"""Prepare validated OpenVINO 22L BERT + OpenVINO G2PW + pure-NumPy reference_native.npz artifacts.

CPU-only (no CUDA required). Reads config JSON from stdin and writes validated artifacts to output dirs.
"""
import argparse
import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Prepare validated OpenVINO 22L BERT, OpenVINO G2PW, and pure-NumPy reference_native.npz."
    )
    parser.add_argument("pos_out", nargs="?", default=None, help="Output directory for ov-frontend artifacts")
    parser.add_argument("--out", dest="opt_out", default=None, help="Output directory for ov-frontend artifacts")
    parser.add_argument(
        "--ref-out",
        dest="ref_out",
        default=None,
        help="Optional output directory for reference_native.npz + manifest.json",
    )
    parser.add_argument(
        "--precision",
        choices=["f32", "bf16", "f16"],
        default=None,
        help="OpenVINO validation precision for 22L BERT & G2PW (defaults to config.ovBertPrecision or bf16)",
    )
    args = parser.parse_args(argv)
    out_dir = args.opt_out or args.pos_out
    if not out_dir:
        parser.error("An output directory is required (positional out_dir or --out DIR)")
    args.out_dir = out_dir
    return args


def _rel_rmse_np(actual, expected):
    import numpy as np
    a = np.asarray(actual, dtype=np.float32)
    b = np.asarray(expected, dtype=np.float32)
    finite = bool(np.isfinite(a).all())
    denom = max(float(np.sqrt(np.mean(b * b))), 1e-6)
    rmse = float(np.sqrt(np.mean((a - b) ** 2)) / denom) if finite else float("inf")
    max_abs = float(np.max(np.abs(a - b))) if finite else float("inf")
    return dict(relativeRmse=rmse, maxAbs=max_abs, finite=finite)


def _write_vocab_txt(tokenizer, dest_path):
    vocab = tokenizer.get_vocab()
    max_id = max(vocab.values())
    ordered = ["[UNUSED]"] * (max_id + 1)
    for token, idx in vocab.items():
        ordered[idx] = token
    Path(dest_path).write_text("\n".join(ordered) + "\n", encoding="utf-8")
    return len(ordered)


def _copy_frontend_assets(source_root, assets_dir):
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    text_dir = Path(source_root) / "GPT_SoVITS" / "text"
    g2pw_model_dir = text_dir / "G2PWModel"
    g2pw_pkg_dir = text_dir / "g2pw"

    copied = {}
    file_copies = [
        (g2pw_model_dir / "POLYPHONIC_CHARS.txt", assets_dir / "POLYPHONIC_CHARS.txt"),
        (g2pw_model_dir / "MONOPHONIC_CHARS.txt", assets_dir / "MONOPHONIC_CHARS.txt"),
        (g2pw_model_dir / "bopomofo_to_pinyin_wo_tune_dict.json", assets_dir / "bopomofo_to_pinyin_wo_tune_dict.json"),
        (g2pw_model_dir / "char_bopomofo_dict.json", assets_dir / "char_bopomofo_dict.json"),
        (g2pw_pkg_dir / "polyphonic.rep", assets_dir / "polyphonic.rep"),
        (g2pw_pkg_dir / "polyphonic-fix.rep", assets_dir / "polyphonic-fix.rep"),
        (text_dir / "opencpop-strict.txt", assets_dir / "opencpop-strict.txt"),
        (text_dir / "tone_sandhi.py", assets_dir / "tone_sandhi.py"),
    ]
    for src, dst in file_copies:
        if not src.is_file():
            raise FileNotFoundError(f"Missing required frontend asset: {src}")
        shutil.copyfile(src, dst)
        copied[dst.name] = str(dst.relative_to(assets_dir.parent)).replace("\\", "/")

    for opt_name in ("cmudict.rep", "cmudict-fast.rep", "engdict-hot.rep"):
        src = text_dir / opt_name
        if src.is_file():
            dst = assets_dir / opt_name
            shutil.copyfile(src, dst)
            copied[opt_name] = str(dst.relative_to(assets_dir.parent)).replace("\\", "/")

    zh_norm_src = text_dir / "zh_normalization"
    if zh_norm_src.is_dir():
        zh_norm_dst = assets_dir / "zh_normalization"
        shutil.copytree(zh_norm_src, zh_norm_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for py_file in zh_norm_dst.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            if "from text.zh_normalization." in content:
                py_file.write_text(
                    content.replace("from text.zh_normalization.", "from ."),
                    encoding="utf-8",
                )

    lid_src = Path(source_root) / "GPT_SoVITS" / "pretrained_models" / "fast_langdetect" / "lid.176.bin"
    if lid_src.is_file():
        lid_dst_dir = assets_dir / "fast_langdetect"
        lid_dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(lid_src, lid_dst_dir / "lid.176.bin")

    return copied


def _export_bert_22l(config, out_dir, val_precision):
    import numpy as np
    import openvino as ov
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from ov_frontend import WordPieceTokenizer

    bert_dir = Path(config["models"]["bert"])
    tok = AutoTokenizer.from_pretrained(str(bert_dir))
    vocab_path = out_dir / "vocab.txt"
    vocab_size = _write_vocab_txt(tok, vocab_path)

    for cfg_name in ("config.json", "tokenizer_config.json"):
        src = bert_dir / cfg_name
        if src.is_file():
            shutil.copyfile(src, out_dir / cfg_name)

    model = AutoModelForMaskedLM.from_pretrained(str(bert_dir)).eval()
    backbone = model.bert if hasattr(model, "bert") and model.bert is not None else model
    if hasattr(backbone, "pooler"):
        backbone.pooler = None
    layers = backbone.encoder.layer
    if len(layers) > 2:
        backbone.encoder.layer = layers[: len(layers) - 2]
        if hasattr(backbone, "config") and hasattr(backbone.config, "num_hidden_layers"):
            backbone.config.num_hidden_layers = len(backbone.encoder.layer)
    kept_layers = len(backbone.encoder.layer)
    for p in backbone.parameters():
        p.requires_grad_(False)

    class BertPruned(torch.nn.Module):
        def __init__(self, b):
            super().__init__()
            self.b = b

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.b(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=False,
            )[0]

    wrapper = BertPruned(backbone).eval()
    sample_text = "早上好,今天也要打起精神,一起把接下来的事情做好吧."
    sample = tok(sample_text, return_tensors="pt")
    wp_tok = WordPieceTokenizer(vocab_path)
    wp_enc = wp_tok.encode(sample_text)
    if not np.array_equal(wp_enc["input_ids"], sample["input_ids"].numpy()):
        raise RuntimeError(
            f"WordPieceTokenizer mismatch vs AutoTokenizer: {wp_enc['input_ids'].tolist()} != {sample['input_ids'].tolist()}"
        )

    t0 = time.perf_counter()
    ov_bert = ov.convert_model(
        wrapper,
        example_input=(sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
        input=[
            ("input_ids", ov.PartialShape([1, -1]), ov.Type.i64),
            ("attention_mask", ov.PartialShape([1, -1]), ov.Type.i64),
            ("token_type_ids", ov.PartialShape([1, -1]), ov.Type.i64),
        ],
    )
    ov_bert.outputs[0].tensor.set_names({"last_hidden_state"})
    bert_xml = out_dir / "bert_22l.xml"
    ov.save_model(ov_bert, str(bert_xml), compress_to_fp16=True)
    export_ms = (time.perf_counter() - t0) * 1000.0

    with torch.inference_mode():
        ref_out = wrapper(sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]).numpy()

    core = ov.Core()
    cfg = {
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_NUM_THREADS": str(max(1, int(config.get("threads") or 4))),
        "INFERENCE_PRECISION_HINT": val_precision,
    }
    t1 = time.perf_counter()
    cm = core.compile_model(str(bert_xml), "CPU", cfg)
    compile_ms = (time.perf_counter() - t1) * 1000.0
    ov_out = cm.create_infer_request().infer(wp_enc)[cm.outputs[0]]
    check = _rel_rmse_np(ov_out, ref_out)
    if not check["finite"] or check["relativeRmse"] >= 0.01:
        raise RuntimeError(f"OpenVINO 22L BERT numeric validation failed (limit 0.01): {check}")

    return dict(
        keptLayers=kept_layers,
        vocabSize=vocab_size,
        exportMs=export_ms,
        compileMs=compile_ms,
        checks=check,
        binBytes=(out_dir / "bert_22l.bin").stat().st_size,
    )


def _export_g2pw(config, out_dir, val_precision):
    import numpy as np
    import openvino as ov
    import onnxruntime as ort
    from ov_frontend import OvG2PW, WordPieceTokenizer

    g2pw_onnx = Path(config["source"]) / "GPT_SoVITS" / "text" / "G2PWModel" / "g2pW.onnx"
    if not g2pw_onnx.is_file():
        raise FileNotFoundError(f"Missing upstream G2PW ONNX at {g2pw_onnx}")

    core = ov.Core()
    t0 = time.perf_counter()
    ov_g2pw = core.read_model(str(g2pw_onnx))
    g2pw_xml = out_dir / "g2pw.xml"
    ov.save_model(ov_g2pw, str(g2pw_xml), compress_to_fp16=True)
    export_ms = (time.perf_counter() - t0) * 1000.0

    # Validate exact polyphone output parity against ORT G2PW on tricky polyphone sentences
    wp_tok = WordPieceTokenizer(out_dir / "vocab.txt")
    t1 = time.perf_counter()
    ov_runner = OvG2PW(out_dir, wp_tok, core, threads=max(1, int(config.get("threads") or 4)), precision=val_precision)
    compile_ms = (time.perf_counter() - t1) * 1000.0

    test_sentences = [
        "早上好，今天也要打起精神，一起把接下来的事情做好吧。",
        "银行行长认为这个行为还行，重量要重新测量。",
    ]
    ov_preds = ov_runner(test_sentences)

    # Compare against upstream G2PWOnnxConverter (CPU ORT)
    ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    from text.g2pw.onnx_api import G2PWOnnxConverter
    ort_conv = G2PWOnnxConverter(
        model_dir=str(g2pw_onnx.parent),
        style="pinyin",
        model_source=config["models"]["bert"],
        enable_non_tradional_chinese=True,
        device="cpu",
    )
    ort_preds = ort_conv(test_sentences)
    if ov_preds != ort_preds:
        raise RuntimeError(f"OpenVINO G2PW polyphone parity mismatch:\nOV:  {ov_preds}\nORT: {ort_preds}")

    return dict(
        exportMs=export_ms,
        compileMs=compile_ms,
        exactPolyphoneParity=True,
        testSentences=len(test_sentences),
        binBytes=(out_dir / "g2pw.bin").stat().st_size,
    )


def _export_reference_native(config, ref_out_dir):
    import numpy as np
    import torch
    from ov_frontend import REF_GRAPH_VERSION, sha256

    ref_out_dir = Path(ref_out_dir)
    if ref_out_dir.exists():
        raise RuntimeError(f"Refusing existing reference output directory: {ref_out_dir}")
    ref_out_dir.mkdir(parents=True, exist_ok=False)

    os.environ["version"] = "v2ProPlus"
    os.environ["bert_path"] = config["models"]["bert"]
    os.environ["SOVITSKIT_G2PW_DEVICE"] = "cpu"
    import onnxruntime
    onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]

    from TTS_infer_pack import TTS as upstream
    from reference_audio import install_reference_audio

    install_reference_audio(upstream)
    cfg = upstream.TTS_Config(
        {
            "custom": dict(
                device="cpu",
                is_half=False,
                version="v2ProPlus",
                t2s_weights_path=config["models"]["gpt"],
                vits_weights_path=config["models"]["sovits"],
                bert_base_path=config["models"]["bert"],
                cnhuhbert_base_path=config["models"]["hubert"],
                bert_device="cpu",
                bert_cpu_dtype="fp32",
            )
        }
    )
    cfg.configs_path = str(Path(config["stateDir"]) / "runtime-infer.yaml")
    tts = upstream.TTS(cfg)

    ref_audio = config["reference"]["audio"]
    ref_text = config["reference"]["text"].strip("\n")
    ref_lang = config["reference"]["language"]
    if ref_text and ref_text[-1] not in upstream.splits:
        ref_text += "。" if ref_lang != "en" else "."

    t0 = time.perf_counter()
    with torch.no_grad():
        tts.set_ref_audio(ref_audio)
        prompt_semantic = tts.prompt_cache["prompt_semantic"].detach().cpu().to(torch.int64).numpy()
        spec, audio_16k = tts.prompt_cache["refer_spec"][0]
        spec = spec.detach().cpu().float()
        sv_emb_t = tts.sv_model.compute_embedding3(audio_16k).detach().cpu().float()
        ge_t, ge512_t = tts.vits_model._resolve_ge([spec], [sv_emb_t])
        ref_phones, ref_bert_t, ref_norm_text = tts.text_preprocessor.segment_and_extract_feature_for_text(
            ref_text, ref_lang, "v2ProPlus"
        )

    npz_path = ref_out_dir / "reference_native.npz"
    np.savez(
        npz_path,
        prompt_semantic=np.ascontiguousarray(prompt_semantic, dtype=np.int64),
        refer_spec=np.ascontiguousarray(spec.numpy(), dtype=np.float32),
        sv_emb=np.ascontiguousarray(sv_emb_t.numpy(), dtype=np.float32),
        ge=np.ascontiguousarray(ge_t.detach().cpu().float().numpy(), dtype=np.float32),
        ge512=np.ascontiguousarray(ge512_t.detach().cpu().float().numpy(), dtype=np.float32),
        ref_phones=np.ascontiguousarray(np.asarray(ref_phones, dtype=np.int64)),
        ref_bert=np.ascontiguousarray(ref_bert_t.detach().cpu().float().numpy(), dtype=np.float32),
        ref_text=np.array(ref_text),
        ref_norm_text=np.array(ref_norm_text),
        ref_language=np.array(ref_lang),
    )
    ref_sha = sha256(npz_path)
    manifest = dict(
        graphVersion=REF_GRAPH_VERSION,
        validated=True,
        referenceFile="reference_native.npz",
        referenceSha256=ref_sha,
        bytes=npz_path.stat().st_size,
        identity=dict(
            audioSha256=sha256(ref_audio),
            sovitsSha256=sha256(config["models"]["sovits"]),
            refText=ref_text,
            refLanguage=ref_lang,
        ),
        extractMs=(time.perf_counter() - t0) * 1000.0,
    )
    (ref_out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def prepare(config, out_dir, ref_out_dir=None, precision=None):
    import openvino as ov
    from ov_frontend import GRAPH_VERSION, REQUIRED_FRONTEND_FILES, VALID_BERT_PRECISIONS, sha256

    out_dir = Path(out_dir)
    if out_dir.exists():
        raise RuntimeError("Refusing existing ov-frontend directory")
    out_dir.mkdir(parents=True, exist_ok=False)

    val_precision = str(precision or config.get("ovBertPrecision") or "bf16").strip().lower()
    if val_precision not in VALID_BERT_PRECISIONS:
        raise ValueError(f"Unsupported ovBertPrecision: {val_precision!r}")

    assets_copied = _copy_frontend_assets(config["source"], out_dir / "assets")
    bert_report = _export_bert_22l(config, out_dir, val_precision)
    g2pw_report = _export_g2pw(config, out_dir, val_precision)

    files_sha = {name: sha256(out_dir / name) for name in REQUIRED_FRONTEND_FILES}
    manifest = dict(
        graphVersion=GRAPH_VERSION,
        validated=True,
        openvino=ov.__version__,
        validationPrecision=val_precision,
        files=files_sha,
        assets=assets_copied,
        modules=dict(bert_22l=bert_report, g2pw=g2pw_report),
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    ref_report = None
    target_ref = ref_out_dir or config.get("referenceNativePath")
    if target_ref:
        ref_path = Path(target_ref)
        if ref_path.suffix.lower() == ".npz":
            ref_path = ref_path.parent
        ref_report = _export_reference_native(config, ref_path)

    return dict(frontend=manifest, reference=ref_report)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    config = json.loads(sys.stdin.readline())
    out = Path(args.out_dir).resolve()
    ref_out = str(Path(args.ref_out).resolve()) if args.ref_out else None

    if out.exists():
        raise RuntimeError("Refusing existing ov-frontend directory")
    if out.with_suffix(".start.json").exists():
        raise RuntimeError("Refusing existing preparation marker")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".start.json"), "x", encoding="utf8") as f:
        json.dump(dict(runtime=dict(pid=os.getpid(), executable=sys.executable)), f)

    os.chdir(config["source"])
    sys.path[:0] = [config["source"], str(Path(config["source"]) / "GPT_SoVITS")]
    with contextlib.redirect_stdout(sys.stderr):
        report = prepare(config, str(out), ref_out_dir=ref_out, precision=args.precision)
    report["runtime"] = dict(pid=os.getpid(), executable=sys.executable)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
