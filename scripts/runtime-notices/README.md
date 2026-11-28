# Binary runtime notices

The archive retains the Node.js license at `node/LICENSE`, the CPython license at
`python/LICENSE_PYTHON.txt`, upstream GPT-SoVITS's license in its source tree, and
the SDK notices at `sdk/package/THIRD_PARTY_NOTICES.md`. Wheel licenses are in the
corresponding package or dist-info directories under `python/Lib/site-packages`.
For jieba and jieba_fast see `sdk/package/licenses/jieba-MIT.txt`.

Supplemental texts from the upstream versions used in these builds:

- [FlatBuffers 25.12.19](https://github.com/google/flatbuffers/blob/v25.12.19/LICENSE)
- [Loguru 0.7.3](https://github.com/Delgan/loguru/blob/0.7.3/LICENSE)
- [Tokenizers 0.21.4](https://github.com/huggingface/tokenizers/blob/v0.21.4/LICENSE)
- [tqdm 4.67.1](https://github.com/tqdm/tqdm/blob/v4.67.1/LICENCE)

The Windows runtime uses an independently replaceable libsndfile decoder and
SoXR. The release companion `sovitskit-0.1.0-runtime-sources.zip` provides
corresponding sources and build information. When the core libsndfile build is
used, its source archive is also in `notices/sources/`. The supported reference
format is WAV. See `audio/` for licenses and `native/LGPL-PYTHON-NOTICE.txt`
for the installed Python libraries covered by the LGPL.

Consult `runtime-components.json` at the archive root for the actual binary
replacements in this build. The Windows system-runtime build changes the MSVC
DLL import name in llvmlite 0.46.0 and the DLL initialization code in
scikit-learn 1.7.2. The original licenses remain in the wheel directories.
Install the x64 VC++ v14 runtime from Microsoft on the target system.
The original, unmodified Intel OpenMP DLLs from the Intel redistribution NuGet
package carry their own terms and third-party notices in `native/`.
Intel MKL has its own license. Restrictions for these proprietary components
apply to those components. The original rights to replace LGPL libraries and
to debug those replacements continue to apply.

The CUDA edition includes NVIDIA libraries from the PyTorch CUDA 12.8 wheel.
Its versioned agreements and acknowledgements are in `nvidia/`. The GPU driver
is supplied by the host. ONNX Runtime's license and third-party notices are
inside `python/Lib/site-packages/onnxruntime/`.
