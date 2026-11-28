"""MIT. Reference decoding without a separate FFmpeg installation. Resampling stays upstream."""
from types import SimpleNamespace

def load_reference_audio(path):
    import numpy as np
    import soundfile as sf
    import torch
    samples,rate=sf.read(str(path),dtype='float32',always_2d=True)
    if not samples.shape[0] or not np.isfinite(samples).all():
        raise ValueError('Reference audio must contain non-empty finite samples')
    return torch.from_numpy(samples.T.copy()),rate

def install_reference_audio(upstream):
    # Scope the loader to this pinned TTS module; leave the global torchaudio
    # module (including speaker Kaldi operations) and Resample untouched.
    upstream.torchaudio=SimpleNamespace(load=load_reference_audio,transforms=upstream.torchaudio.transforms)
