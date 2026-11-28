"""Inspect generated PCM16 WAVs with Python stdlib; does not assess voice quality."""
import array
import hashlib
import json
import math
from pathlib import Path
import sys
import wave

results = []
for name in sys.argv[1:]:
    path = Path(name)
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16: {path}")
        frames = wav.getnframes()
        samples = array.array("h", wav.readframes(frames))
        if sys.byteorder != "little":
            samples.byteswap()
        if not frames or len(samples) != frames or not any(samples):
            raise ValueError(f"Empty, truncated or silent WAV: {path}")
        results.append(dict(path=str(path.resolve()), sampleRate=wav.getframerate(), frames=frames, seconds=frames / wav.getframerate(), peak=max(abs(s) for s in samples), rms=math.sqrt(sum(s*s for s in samples)/len(samples)), clippedSamples=sum(abs(s) >= 32767 for s in samples), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
print(json.dumps(results, ensure_ascii=False, indent=2))
