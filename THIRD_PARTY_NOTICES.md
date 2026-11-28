# Third-party components

SovitsKit's new TypeScript, Python bridge and setup scripts are MIT. This is not a license declaration for all components in a configured runtime.

| Component | Verified revision / source | Terms and handling |
| --- | --- | --- |
| Cortico distribution manager | [wocwang/cortico-world-gpt-sovits-for-coopanion](https://github.com/wocwang/cortico-world-gpt-sovits-for-coopanion/tree/dabb26938865e80dbd9b7a85742fe113a062c36c) | MIT, Copyright 2026 Phantivia. Design reference only; no copied source. License retained under `licenses/`. |
| GPT-SoVITS Python runtime | [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/e91506f1fba265e1841617c3042a1573206a7351) | MIT. Local runtime preparation (`scripts/prepare-runtime.ps1`) preserves the upstream source LICENSE and applies SovitsKit's MIT patch (`patches/gpt-sovits-e91506f1.patch` via `scripts/apply-upstream-patch.py`) to 6 inference files (`AR/models/t2s_model.py`, `AR/models/utils.py`, `module/models.py`, `text/g2pw/onnx_api.py`, `TTS_infer_pack/TextPreprocessor.py`, `TTS_infer_pack/TTS.py`) for fused TRT hooks, cooperative cancellation, static KV cache, 22-layer BERT CPU/GPU routing, and reference lifecycle offloading. Python dependencies and data keep their own terms. |
| GPT-SoVITS-cpp | [GPT-SoVITS-Devel/GPT-SoVITS-cpp](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS-cpp/tree/384a2f995c48ef1903373ac8814569a8925779ba) | Apache-2.0, full text in `licenses/GPT-SoVITS-cpp-Apache-2.0.txt`. No compiled engine or upstream implementation is shipped in this first phase. Before distribution preserve source notices, record modifications and audit submodule licenses. No root NOTICE file was present at this revision; that does not remove per-file notices or dependency obligations. |
| GPT-SoVITS base models / HuBERT | [lj1995/GPT-SoVITS](https://huggingface.co/lj1995/GPT-SoVITS), [TencentGameMate/chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base) | Model-specific terms must be checked at the downloaded revision before bundling; source MIT alone is insufficient. |
| Chinese BERT | [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) | Apache-2.0 model card; preserve model license when distributing. |
| G2PW / ERes2NetV2 | [GitYCC/g2pW](https://github.com/GitYCC/g2pW), [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker) | Apache-2.0 upstream projects; downloaded checkpoints/dictionaries require provenance verification. Local reuse only. |
| jieba / jieba_fast | [fxsjy/jieba](https://github.com/fxsjy/jieba) | MIT (`licenses/jieba-MIT.txt`). Chinese word segmentation used by the user-prepared Python frontend; not bundled in the npm package. |
| fastText lid.176.bin | [fastText language identification](https://fasttext.cc/docs/en/language-identification.html) | CC BY-SA 3.0 for this model, not MIT. Not bundled. |
| SoundFile / libsndfile | [SoundFile 0.13.1](https://python-soundfile.readthedocs.io/en/0.13.1/), [libsndfile](https://github.com/libsndfile/libsndfile) | SoundFile is BSD-3-Clause; libsndfile is LGPL. The Windows wheel supplies the native decoder for reference WAVs. Neither implementation nor native binaries are bundled in this npm package. User-prepared dependencies retain their separate licenses. |
| Optional upstream TorchCodec / native audio | [PyTorch TorchCodec](https://github.com/meta-pytorch/torchcodec), [FFmpeg](https://ffmpeg.org/) | TorchCodec 0.9.1 is BSD-3-Clause; the observed FFmpeg 8.0.1 conda-forge `gpl_h74fd8f1_907` build declares GPL-2.0-or-later. Neither is bundled. User-built/native components retain their own terms; an executable alone is insufficient for TorchCodec shared-library decoding. |
| CUDA / cuDNN / TensorRT / CUPTI diagnostic tooling | [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html), [TensorRT agreement](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html) | NVIDIA terms; verify exact version and redistributable list. Neither SDK nor DLLs bundled. TensorRT engines require version/GPU-specific provenance. Repository-only JIT diagnostics call an existing CUPTI SDK; this does not relicense it as MIT. |
| ggml / ggml-vulkan C API headers & runtime | [ggml-org/ggml](https://github.com/ggml-org/ggml) / [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT. Minimal C API headers and upstream `LICENSE` are vendored under `native/ggml_gpt/third_party/ggml/` to build SovitsKit's MIT C++ bridge `sovitskit_ggml_gpt.cpp`. Compiled `ggml.dll` / `ggml-base.dll` / `ggml-vulkan.dll` / `ggml-cpu-*.dll` runtimes are user-supplied and never bundled in Git or npm. |
| Intel OpenVINO Runtime | [openvinotoolkit/openvino](https://github.com/openvinotoolkit/openvino) (`openvino==2026.4.1`) | Apache-2.0. Used for optional `ov-cpu`, `ggml-ov`, and `ggml-ov-native` execution (`ov_frontend.py`, `ov_sovits.py`, `ov_gpt_prefill.py`). User-prepared Python dependency; never bundled in npm. |
| Lightweight Zero-PyTorch iGPU frontend deps | `numpy`, `psutil` (BSD-3-Clause), `pypinyin` (MIT), `jieba_fast` (MIT), `cn2an` (MIT), `OpenCC` (Apache-2.0) | Listed in `requirements/igpu-native.txt` for `acceleration: "ggml-ov-native"`. User-prepared Python dependencies; never bundled in npm. |

The table describes the npm SDK. The optional Windows CPU and CUDA ZIPs also
ship Node.js, CPython, pinned GPT-SoVITS inference code and the selected binary
dependencies. See `runtime-components.json`, `installed-wheels.lock.txt`,
`notices/` and each installed distribution's notices in those archives. The CUDA
edition includes CUDA and cuDNN DLLs from the Torch wheel. TensorRT is obtained
separately. Both inference profiles decode reference WAVs through SoundFile.

In the 0.1.0 assembled environments, the SoundFile decoder and the SoXR
extension are built from the accompanying sources. The two Intel OpenMP DLLs
are the unmodified Intel NuGet redistributables. Windows supplies the UCRT and
the user installs the x64 VC++ v14 runtime. The SDK's MIT and Apache licenses
cover their respective source files. The native libraries retain their own
notices and license terms. See the release's `runtime-sources.zip` companion
and the actual attachment list in the [0.1.0 release notes](docs/releases/0.1.0.md).

The local `assemble-python.py` tool copies observed inference dependencies into private runtime storage, retaining CPython/package license files and a version/license inventory. This copy is excluded from npm/Git and has not received a complete binary redistribution audit. The TensorRT identity probe uses an already installed NVIDIA SDK only to check local compatibility; its engine and SDK are excluded from distribution.

The optional real speaker engine exports unmodified `ERes2NetV2.forward3` from the runtime's Apache-2.0 3D-Speaker implementation. Its copyright/attribution is retained in `licenses/ERes2NetV2-NOTICE.txt`; the implementation header stays in the runtime. Export uses the official PyTorch ONNX interface (PyTorch BSD-style terms) and ONNX (Apache-2.0), reused from existing installations. TensorRT remains under NVIDIA terms. Exported ONNX/plan files, checkpoints, copied Python dependencies and test audio are excluded from npm/Git; this does not relicense them as MIT.

AnifLive is solely an external black-box comparison target. Its PolyForm Noncommercial implementation was not inspected, copied, translated, or vendored.

`python/minimal_t2s.py` is derived from `GPT_SoVITS/AR/models/t2s_model.py` in
[GPT-SoVITS_minimal_inference](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS_minimal_inference/tree/6916eb2e9c227aeb28468ce6fa86ad5b17ead532),
commit `6916eb2e9c227aeb28468ce6fa86ad5b17ead532`, Apache-2.0. The upstream
SoundStorm/VALL-E references remain in the source header. The license is retained
as `licenses/GPT-SoVITS-minimal-Apache-2.0.txt`; no root NOTICE file exists in that revision.
SovitsKit changes its step attention from a variable KV slice to an equivalent
fixed-capacity KV attention mask to avoid TensorRT shape-input synchronization.
`trt_ar.py` integrates a unified single-engine dual-profile FP16 transformer export
(`transformer.plan`, Profile 0 static step + Profile 1 dynamic prefill) using those Apache
transformer implementations. Sampling and streaming continue through the pinned
MIT runtime. These files do not turn the Apache implementation or generated model
engines into MIT assets. No upstream model data is included.

The first developer code package never distributes models or an inference runtime.
`requirements/` records version constraints and official preparation sources, not
a claim that the old installed tree is a verified original-artifact lock. Users
can build/prepare their own backend; optional precompiled CPU/CUDA/TRT artifacts
require their own binary provenance, notices and redistribution review. Those
optional artifacts are not prerequisites for the source/npm SDK release.
