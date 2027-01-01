"""Convert a validated native SoVITS bundle to compact OpenVINO IR with polyphase upsampling."""
import argparse
import json
from pathlib import Path
import shutil

import ov_sovits


def replace_upsamplers(model, rates):
    """Factor the vocoder's stride-S transposed convolutions into S ordinary FIR phases."""
    import numpy as np
    import openvino.opset13 as op

    layers = [n for n in model.get_ordered_ops() if n.get_type_name() == "ConvolutionBackpropData"]
    if not layers or len(layers) != len(rates):
        raise ValueError("Vocoder upsampling layers do not match the native SoVITS rates")

    for layer, stride in zip(layers, rates):
        attrs = layer.get_attributes()
        kernel = layer.input_value(1).get_node()
        if (layer.get_input_size() != 2 or kernel.get_type_name() != "Constant"
                or attrs["strides"] != [stride] or attrs["dilations"] != [1]
                or attrs["output_padding"] != [0] or attrs["auto_pad"] != "explicit"
                or attrs["pads_begin"] != attrs["pads_end"]):
            raise ValueError(f"Unsupported vocoder upsampling geometry at {layer.friendly_name}")
        weights = kernel.data
        inputs, outputs, width = weights.shape
        padding = attrs["pads_begin"][0]
        taps, remainder = divmod(width, stride)
        if remainder or width - 2 * padding != stride:
            raise ValueError(f"Unsupported kernel width or padding at {layer.friendly_name}")

        # For phase r, output[t*S+r] sums x[t-j] * kernel[j*S+r]. Reverse
        # the tap axis because OpenVINO's forward convolution is a correlation.
        phases = weights.reshape(inputs, outputs, taps, stride).transpose(1, 3, 0, 2)
        filters = np.ascontiguousarray(phases[:, :, :, ::-1].reshape(outputs * stride, inputs, taps))
        pad = [taps - 1]
        y = op.convolution(layer.input_value(0), op.constant(filters), [1], pad, pad, [1])
        y = op.reshape(y, [1, outputs, stride, -1], False)
        y = op.reshape(op.transpose(y, [0, 1, 3, 2]), [1, outputs, -1], False)
        # Interleave the phases before cropping. Padding is in output samples.
        if padding:
            y = op.slice(y, [padding], [-padding], [1], [2])
        layer.output(0).replace(y.output(0))
    model.validate_nodes_and_infer_types()


def validate_ir(core, source, target, name):
    import numpy as np
    from prepare_ov_frontend import _rel_rmse_np

    cfg = {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": "4"}
    original = core.compile_model(str(source), "CPU", cfg).create_infer_request()
    optimized = core.compile_model(str(target), "CPU", cfg).create_infer_request()
    rng = np.random.default_rng(9001)

    def signal(channels, frames):
        return rng.standard_normal((1, channels, frames), dtype=np.float32) * 0.5

    checks = {}
    for frames in (25, 46):
        if name == "encoder":
            feed = dict(y=signal(768, frames), text=rng.integers(1, 40, (1, 16), dtype=np.int64), ge=signal(512, 1))
        else:
            feed = dict(latent=signal(192, frames), mask=np.ones((1, 1, frames), np.float32), ge=signal(1024, 1))
        expected = original.infer(feed)
        actual = optimized.infer(feed)
        for port, ref in expected.items():
            value = actual[port.any_name]
            if value.shape != ref.shape:
                raise RuntimeError(f"{name}.{port.any_name} shape changed from {ref.shape} to {value.shape}")
            check = _rel_rmse_np(value, ref)
            if not check["finite"] or check["relativeRmse"] > 0.01:
                raise RuntimeError(f"{name}.{port.any_name} IR validation failed at {frames} frames: {check}")
            checks[f"{port.any_name}-{frames}"] = check
    return checks


def convert(source, output):
    import numpy as np
    import openvino as ov

    manifest = ov_sovits.verify_native_manifest(source, {})
    if manifest.get("sourceMode") == ov_sovits.POLYPHASE_IR:
        raise ValueError("Expected an original native SoVITS ONNX bundle")
    aux = source / (manifest.get("auxFile") or ov_sovits.AUX_FILENAME)
    with np.load(aux, allow_pickle=False) as arrays:
        rates = arrays["upsample_rates"].tolist()

    output.mkdir(parents=True, exist_ok=False)
    core = ov.Core()
    checks = {}
    for name in ("encoder", "flow_decoder"):
        src = source / f"{name}.onnx"
        xml = output / f"{name}.xml"
        model = core.read_model(str(src))
        if name == "flow_decoder":
            replace_upsamplers(model, rates)
        ov.save_model(model, str(xml), compress_to_fp16=True)
        checks[name] = validate_ir(core, src, xml, name)

    shutil.copyfile(aux, output / ov_sovits.AUX_FILENAME)
    report = dict(
        identity=manifest["identity"], sourceMode=ov_sovits.POLYPHASE_IR, validated=True,
        openvino=ov.__version__, validationPrecision="f32", checks=checks,
        models={name: ov_sovits.sha256(output / name) for name in ov_sovits.IR_MODELS},
        auxFile=ov_sovits.AUX_FILENAME, auxSha256=manifest["auxSha256"],
    )
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output)["checks"], indent=2))
