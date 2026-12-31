"""Extract one CPU reference with the existing v2ProPlus preparation pipeline."""
import json
import sys
from pathlib import Path

import soundfile as sf

from ov_frontend import load_reference_native
from prepare_ov_frontend import _export_reference_native


def main():
    config = json.load(sys.stdin)
    info = sf.info(config["reference"]["audio"])
    if info.format not in ("WAV", "WAVEX") or info.channels not in (1, 2) or not 3 <= info.duration <= 10:
        raise ValueError("Expected a 3–10 second mono or stereo WAV reference")

    source = config["source"]
    sys.path[:0] = [source, str(Path(source) / "GPT_SoVITS")]
    output = Path(config["stateDir"]) / "reference"
    _export_reference_native(config, output)
    load_reference_native(output)


if __name__ == "__main__":
    main()
