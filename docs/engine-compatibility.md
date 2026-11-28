# Standard TensorRT Engine Compatibility

SovitsKit uses **standard NVIDIA TensorRT 10.x plans** (not TensorRT-RTX). Builders do not enable `VERSION_COMPATIBLE` or cross-GPU hardware compatibility levels.

## 1. Engine Architecture (3 Core Plans + Optional Speaker Plan)

| Command | Output Artifacts | Graph Version & Build Policy | Validated Scope & Fallback |
| --- | --- | --- | --- |
| `prepare-trt-gpt` | `manifest.json`, `transformer.plan` (plus `transformer.onnx`) | `unified-dual-profile-transformer-v3`, FP16, `builder_optimization_level=5`, 512 MiB workspace | Single unified dual-profile engine: **Profile 0** static step (`x: [1,1,512]`, `kv: [24,1,512,512]`) with single-slot in-place KV update + CUDA Graph; **Profile 1** dynamic prefill (`q_len: 16..511`). Requires 24 layers, hidden dim 512, batch 1. Out-of-range inputs fall back transparently to PyTorch. |
| `prepare-trt-sovits` | `manifest.json`, `encoder.plan`, `flow_decoder.plan` (plus `.onnx`) | `sovits-streaming-cores-v2`, FP16, `builder_optimization_level=5`, 512 MiB workspace, `flowDecoderMaxFrames=160` | `encoder.plan`: 16–512 frames, 1–256 phones, speed 1. Fused `flow_decoder.plan`: 8–160 frames (`FLOW_DECODER_MAX_FRAMES=160`). Segments > 160 frames fall back losslessly to PyTorch. Streaming overlap, projection, noise, and reference encoders remain PyTorch. |
| `prepare-trt-speaker` | `<name>.plan`, `<name>.json` (plus `.onnx`) | `ERes2NetV2-forward3-real-speaker-encoder`, `STRONGLY_TYPED` FP16, 256 MiB workspace | Optional `trt-speaker` mode: `forward3` for 64–1024 mel frames. For fixed-reference workloads, `cacheSpeaker: true` already eliminates warm speaker calls (0 ms). |

At runtime, `transformer.plan` is deserialized **once** and forked across Profile 0 (step) and Profile 1 (prefill). All active GPT and SoVITS `ExecutionContext` instances share a single peak-sized CUDA scratch buffer (`Engine.share_device_memory`), and TRT-replaced PyTorch weights stay offloaded on CPU unless a fallback call lazily restores them.

## 2. Strict Cache Identity Contract (v2)

Every manifest is verified **before** plan deserialization. The v2 contract binds:

- Operating system, CPU architecture, and pointer width.
- Installed TensorRT package/variant versions and runtime `trt.__version__`.
- GPU UUID and compute capability.
- Model checkpoint SHA-256 (`gpt` / `sovits` / `eres2net`), upstream module source hashes, exporter/build-function SHA-256, `graphVersion`, capacity bounds (`maxLength`, `flowDecoderMaxFrames`), and build flags.
- Mandatory SHA-256 checksum of every `.plan` file and `validated: true`.

Any mismatch rejects the engine before deserialization and falls back cleanly to ordinary PyTorch CUDA with an explicit `fallbackReason` (never silently switching to CPU). Do **not** copy `.plan` files across machines, GPUs, OSes, or TensorRT versions.

> Upgrading from older legacy split-plan layouts: engines with an older `graphVersion` are rejected automatically before deserialization. Rebuild into a fresh directory with `prepare-trt-gpt` and `prepare-trt-sovits`.

## 3. Legacy Manifest Migration (Same-Host Only)

Legacy manifests that lack `engineContract` (schema v2) do not silently inherit the host OS. If an operator has an otherwise-compatible plan built on the **same Windows host**, it can be explicitly attested with `scripts/migrate-engine-contract.py --attest-built-on-this-windows-host`. The script parses (never executes) the recorded exporter source, verifies hashes/GPU/TensorRT match, and writes an exclusive `<manifest>.contract-v2.json` sidecar without modifying existing plans. If any field differs, rebuild into a new directory instead.

## 4. Initialization & Resource Failure Policy

- **Compatibility / missing dependency errors**: Fall back transparently to ordinary PyTorch CUDA with `fallbackReason` populated (restoring deferred weights to GPU automatically).
- **Runtime / OOM errors during TRT deserialization or context creation**: Guarded by `@guarded_initialization`, which releases partial owned references and raises a fatal error so the worker exits cleanly and releases its full CUDA context. The client must close that `Session` and start a new one once VRAM is available (optionally with `acceleration: "none"` or Tier B `bertDevice: "cpu"`). No half-initialized TRT state or silent CPU switch is ever permitted.

## 5. iGPU Native (`ggml-vulkan` + OpenVINO) Artifacts & Device Isolation

SovitsKit 0.3.0 adds an integrated-GPU runtime (`device: "igpu"`, `acceleration: "ggml-ov-native"` / `"ggml-ov"` / `"ov-cpu"`) with strict manifest verification and discrete-GPU isolation:

| Command | Output Artifacts | Verification & Isolation Policy |
| --- | --- | --- |
| `prepare-ggml-gpt` | `manifest.json`, `weights.ggsv`, `gpt_aux.npz` (optional `prefill.onnx`) | Validates `graphVersion`, `validated: true`, and SHA-256 of `weights.ggsv` / `gpt_aux.npz` / checkpoint. `sovitskit_ggml_gpt.dll` strictly selects `GGML_BACKEND_DEVICE_TYPE_IGPU` and refuses discrete GPUs; worker launch forces `CUDA_VISIBLE_DEVICES=""` and disables implicit Vulkan layers. |
| `prepare-ov-sovits` | `manifest.json`, `encoder.onnx`, `flow_decoder.onnx`, `sovits_aux.npz` | Validates SHA-256 of all ONNX/NPZ files and refuses discrete GPU selection when `device: "igpu"`. Compiled OpenVINO blobs cache under `ovCacheDirectory` (`stateDir/cache/openvino`). |
| `prepare-ov-frontend` | `manifest.json`, `bert_22l.{xml,bin}`, `vocab.txt`, `g2pw.{xml,bin}`, plus `reference_native.npz` | Validates all frontend file digests and `reference_native.npz` manifest before starting `worker_igpu_native.py` (Zero-PyTorch runtime). |
| `prepare-igpu-native` | All of the above in one directory tree | One-shot export of the complete Zero-PyTorch native iGPU artifact set from a PyTorch build environment. |
