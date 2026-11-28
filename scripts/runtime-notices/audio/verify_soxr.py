"""Validate a selected SoXR build; optionally compare a reference run's arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package_directory", type=Path)
    parser.add_argument("--output-npz", type=Path)
    parser.add_argument("--reference-npz", type=Path)
    args = parser.parse_args()
    directory = args.package_directory.resolve()
    sys.path.insert(0, str(directory))
    import numpy as np
    import soxr

    module = Path(soxr.soxr_ext.__file__).resolve()
    assert module.parent.parent == directory
    assert soxr.__version__ == "1.0.0"
    assert soxr.__libsoxr_version__ == "0.1.3-14-ga66f3ee"
    interior = slice(1024, -1024)
    time = np.arange(48000, dtype=np.float64) / 48000
    tone = soxr.resample(np.sin(2 * np.pi * 1000 * time), 48000, 16000, quality="VHQ")
    expected = np.sin(2 * np.pi * 1000 * np.arange(16000) / 16000)
    tone_error = float(np.max(np.abs((tone - expected)[interior])))
    assert tone_error < 1e-5
    rejected = soxr.resample(np.sin(2 * np.pi * 12000 * time), 48000, 16000, quality="VHQ")
    rejection_db = float(20 * np.log10(max(float(np.sqrt(np.mean(rejected[interior] ** 2))), 1e-30) / np.sqrt(0.5)))
    assert rejection_db < -80
    dc = soxr.resample(np.ones(48000), 48000, 16000, quality="VHQ")
    dc_error = float(np.max(np.abs(dc[interior] - 1)))
    assert dc_error < 1e-6
    impulse = np.zeros(48000)
    impulse[4800] = 1
    response = soxr.resample(impulse, 48000, 16000, quality="VHQ")
    assert int(np.argmax(np.abs(response))) == 1600
    assert abs(float(response.sum()) - 1 / 3) < 1e-6

    rng = np.random.default_rng(20261117)
    original = rng.uniform(-0.8, 0.8, (48000, 2)).astype(np.float32)
    arrays = {}
    for in_rate, out_rate in ((48000, 16000), (44100, 24000), (16000, 48000)):
        for dtype in (np.float32, np.float64, np.int16, np.int32):
            scale = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1
            signal = (original * scale).astype(dtype)
            key = f"{in_rate}_{out_rate}_{np.dtype(dtype).name}"
            arrays[key] = soxr.resample(signal, in_rate, out_rate, quality="HQ")
            assert arrays[key].shape == (round(len(signal) * out_rate / in_rate), 2)
            assert arrays[key].dtype == dtype
            assert np.isfinite(arrays[key]).all()
    stream = soxr.ResampleStream(48000, 16000, 2, dtype="float32", quality="HQ")
    chunks = [stream.resample_chunk(original[start:start + 997], last=start + 997 >= len(original))
              for start in range(0, len(original), 997)]
    stream_error = float(np.max(np.abs(np.concatenate(chunks) - arrays["48000_16000_float32"])))
    assert stream_error < 1e-6
    comparison = {}
    if args.reference_npz:
        with np.load(args.reference_npz) as reference:
            assert set(reference.files) == set(arrays)
            for key, result in arrays.items():
                assert result.shape == reference[key].shape
                scale = np.iinfo(result.dtype).max if np.issubdtype(result.dtype, np.integer) else 1
                error = float(np.max(np.abs(result.astype(np.float64) - reference[key].astype(np.float64))) / scale)
                assert error < 2e-6, (key, error)
                comparison[key] = error
    if args.output_npz:
        np.savez(args.output_npz, **arrays)
    print(json.dumps({"result": "passed", "soxr": soxr.__version__,
                      "libsoxr": soxr.__libsoxr_version__,
                      "pyd_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
                      "passband_1khz_max_error": tone_error,
                      "stopband_12khz_at_16khz_output_db": rejection_db,
                      "dc_max_error": dc_error, "impulse_peak_output_sample": 1600,
                      "stream_vs_oneshot_max_error": stream_error,
                      "rate_dtype_stereo_cases": len(arrays),
                      "reference_normalized_max_errors": comparison}, indent=2))


if __name__ == "__main__":
    main()
