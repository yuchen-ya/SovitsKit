"""Check the release's soundfile wrapper against the locally built core DLL.

Run with the release Python, passing a directory containing soundfile.py,
_soundfile.py and _soundfile_data/libsndfile_x64.dll. Uses no test framework.
"""

import argparse
import io
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("soundfile_directory", type=Path)
    args = parser.parse_args()
    directory = args.soundfile_directory.resolve()
    sys.path.insert(0, str(directory))
    import numpy as np
    import soundfile as sf

    expected_dll = directory / "_soundfile_data" / "libsndfile_x64.dll"
    assert Path(sf._full_path).resolve() == expected_dll
    assert sf.__libsndfile_version__ == "1.2.2"
    cases = []
    for samplerate in (16000, 24000, 32000, 44100, 48000):
        for channels in (1, 2):
            signal = (0.5 * np.sin(np.arange(1000) * 0.071)).astype(np.float32)
            if channels == 2:
                signal = np.column_stack((signal, signal * 0.5))
            for subtype, tolerance in (("PCM_16", 4e-5), ("PCM_24", 2e-7), ("FLOAT", 1e-7)):
                buffer = io.BytesIO()
                sf.write(buffer, signal, samplerate, format="WAV", subtype=subtype)
                buffer.seek(0)
                recovered, rate = sf.read(buffer, dtype="float32")
                assert rate == samplerate
                assert recovered.shape == signal.shape
                assert np.max(np.abs(recovered - signal)) < tolerance
                cases.append([samplerate, channels, subtype])
    formats = sf.available_formats()
    assert "WAV" in formats
    assert all(name not in formats for name in ("FLAC", "OGG", "MP3"))
    print(json.dumps({"result": "passed", "soundfile": sf.__version__,
                      "libsndfile": sf.__libsndfile_version__,
                      "loaded_dll": str(expected_dll), "wav_cases": cases,
                      "formats": formats}, indent=2))


if __name__ == "__main__":
    main()
