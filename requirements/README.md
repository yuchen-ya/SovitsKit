# Developer inference profiles

These are preparation recipes for a developer-owned Windows x64 / CPython 3.11 (reference 3.11.18)
inference environment. The code package ships no interpreter, native binaries,
model or audio. npm/SDK does not run these commands automatically.

- `runtime-zh.txt`: direct imports for V2ProPlus with the Chinese frontend.
- `cpu.txt`: matching official CPU Torch/torchaudio plus CPU ORT. CUDA-wheel CPU execution is also supported.
- `cuda128.txt`: Torch/torchaudio 2.9.1+cu128 and ORT GPU 1.23.2.
- `ort-rtx50-cu128.txt`: optional ORT-only replacement for the prepared CUDA 12.8 profile; pins the Windows CPython 3.11 wheel with native RTX 5080 kernels. See [developer setup](../docs/developer-setup.md) for installation.
- `trt-cu13.txt`: optional standard TensorRT 10.16.1.11 and ONNX export dependencies; not TensorRT-RTX.
- `build-inputs.lock.txt`: the same two build-tool source artifacts pinned by SHA256.
- `build.txt`: setuptools/wheel used to build the source inputs with an existing compiler.
- `reference-versions.txt`: transitive constraints. A constraint does not install unused packages and is not a complete environment lock.

`cpu-inputs.lock.txt`, `cuda128-inputs.lock.txt` and `trt-cu13-inputs.lock.txt`
lock original Windows/Python-specific pip input wheels and source archives by
SHA256. Source URLs and sizes are in `cpu-inputs.sources.json` and
`gpu-inputs.sources.json`; the latter supplies GPU replacements/additions and
explicit profile membership. Choose one profile, not all lock files together.
They do not lock Python, Windows/MSVC, native system libraries, user models or
locally compiled source-package outputs. Build tools must exist before using
`--no-build-isolation`; a local wheelhouse is required for offline installation.
See [developer setup](../docs/developer-setup.md) for commands and prerequisites.

PyPI is the common source; Torch uses its official CPU/cu128 indexes. The actual
TRT libs wheel is hosted by NVIDIA and is much larger than the PyPI downloader
stub. A GPU input lock references that wheel directly by hash in your wheelhouse.
Do not install both ORT distributions into one environment. A CPU session may
use the GPU distribution while restricting its actual providers to CPU.

Reference WAV decoding uses the platform-specific SoundFile 0.13.1 wheel,
including libsndfile. A source-only SoundFile wheel needs a separate native
library. A separate FFmpeg/TorchCodec installation is not required for this WAV
path. Interpreter, compiler, system libraries and user models remain outside
the pip input locks. check_environment.py is preflight, not a speech test.

Publisher declarations and retained license inventories do not grant complete
binary redistribution permission. Python, FFmpeg, CUDA/cuDNN/TensorRT and every
other component retain their terms. Optional precompiled environments require
separate provenance, notices and redistribution review. That optional work is
not a prerequisite for the source/npm SDK, and never permits bundling models.
