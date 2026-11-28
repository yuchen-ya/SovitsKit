# Performance & Measurement Protocol

## 1. Verified Reference Benchmarks (0.3.0)

Recorded on a **single standalone Windows x64 host** (**NVIDIA GeForce RTX 5080 16 GB, driver 616.92 + AMD Ryzen 7 9700X, 4 threads + integrated 2-CU AMD Radeon(TM) Graphics**) using **GPT-SoVITS V2ProPlus** (upstream commit `e91506f1fba265e1841617c3042a1573206a7351`), identical weights and reference audio, **zero acoustic quantization** (`zh`, `streaming=true`, `seed=9001`, `topK=5`, `topP=0.8`, `temperature=0.7`).

- **Sanitized raw verification data**: [benchmark-evidence-0.3.0.json](benchmark-evidence-0.3.0.json) (and archived [benchmark-evidence-0.2.0.json](benchmark-evidence-0.2.0.json)) publishes the exact per-run raw sample arrays (`n=100` official CUDA, `n=20` Tier A/B, `n=9` iGPU native/R1), NVML/RSS milestones, PyTorch byte counters, and PCM SHA-256 digests without private audio files.
- **Percentile method**: All P50 / P95 statistics use linear interpolation (`idx = (n - 1) * q` on sorted samples) and are verified programmatically against `demo/data.json` by `test/benchmark-data.test.mjs`.
- **Scope disclaimers**:
  - All VRAM deltas are **single-host RTX 5080 WDDM whole-GPU `nvidia-smi` deltas** against pre-run idle median; they were **not** co-run with other GPU workloads (LLMs, games, or concurrent renderers). Startup/first-request peaks are reported separately from warm steady-state deltas.
  - Per-module stacked VRAM bars in `demo/` are **ablation / Torch-NVML estimates**, not direct per-module hardware counters; raw NVML milestones and PyTorch allocator bytes are reported below and in `benchmark-evidence-0.2.0.json`.
  - **Audio parity**: FP16 TensorRT uses zero acoustic quantization (no FP8/INT8), but is **not bit-exact** to PyTorch CUDA (`Log-Mel Cos 0.99908`, `4.96 s` vs `4.88 s`) due to FP16 operator fusion/reordering. Tier A and Tier B produced identical PCM SHA-256 (`dd7b568c...` single-sentence, `d2b14d48...` multi-sentence) on the tested `seed=9001` samples (32 single-sentence + 3 multi-sentence runs).

### GPU Streaming (Official CUDA `n=100` warm runs; Tier A/B `n=20` warm runs)

| Metric | Official GPT-SoVITS (CUDA, `n=100`) | SovitsKit Default · Tier A (`n=20`) | SovitsKit Low-VRAM · Tier B (`n=20`) |
| --- | --- | --- | --- |
| Configuration | Unpatched PyTorch FP16 + G2PW CUDA FP32 + 24L BERT CUDA | 3-plan FP16 TRT + G2PW CPU FP32 + 22L BERT GPU FP16 | 3-plan FP16 TRT + G2PW CPU FP32 + 22L BERT CPU BF16 + async prefetch |
| Process Startup (`startupMs`) | 7,855 ms | 7,794 ms | 7,059 ms |
| First Request (`firstReqFirstPcmMs`) | 11,910 ms | 17,551 ms | 6,978 ms |
| Step CUDA Graph Setup | 0 ms | 29.0 ms | 32.6 ms |
| **Warm TTFA P50 / P95** | 166.31 ms / 192.41 ms | **68.10 ms / 74.82 ms** (-59.1%) | **87.66 ms / 91.10 ms** (-47.3%) |
| **Warm TTFA Min / Max** | 142.87 ms / 246.30 ms | 63.00 ms / 78.77 ms | 83.15 ms / 93.61 ms |
| **Warm Total P50 / P95** | 671.30 ms / 738.66 ms | **207.92 ms / 223.07 ms** (-69.0%) | **227.31 ms / 237.68 ms** (-66.1%) |
| Output Audio / Real-Time Factor | 4.88 s · 7.27× (RTF 0.1376) | 4.96 s · **23.86×** (RTF 0.0419) | 4.96 s · **21.82×** (RTF 0.0458) |
| Cancel ACK Latency | 5.68 ms (`py311-cuda-interface`) | **1.10 ms** | 1.81 ms |
| **Warm Steady VRAM Δ (NVML)** | +3,152 MiB (warm plateau median) | **+1,414 MiB** post-first / +1,485 MiB post-formal (-55.1% / -52.9%) | **+751 MiB** post-first / +730 MiB post-formal (-76.2% / -76.8%) |
| Loaded Idle / **Peak VRAM Δ** | — / +3,315 MiB peak | +1,303 MiB / **+2,009 MiB peak** (-39.4%) | +693 MiB / **+1,132 MiB peak** (-65.9%) |
| Torch Allocated / Reserved / Peak | — / — / 1,410.3 MiB peak | 685.8 / 744.0 / 694.8 MiB | 104.1 / 134.0 / 113.2 MiB |
| Multi-Sentence (8.62 s audio) | — | 79.5 ms TTFA / 344.0 ms total (RTF 0.0399) | 90.8 ms TTFA / 354.6 ms total (RTF 0.0411) |
| Audio Parity (Tested Samples) | Baseline (`9c04f515`) | Log-Mel Cos 0.9991 vs official; 32/32 self-consistent (`dd7b568c`) | Log-Mel Cos 0.9991 vs official; matches Tier A SHA-256 on tested 32+3 samples (`dd7b568c`) |

### Integrated GPU Streaming — Zero-PyTorch Native (`n=9` warm runs, AMD Ryzen 7 9700X 2-CU iGPU, 0 MiB dGPU VRAM)

CUDA is isolated via `CUDA_VISIBLE_DEVICES=""` and `ggml-vulkan` strictly selects `GGML_BACKEND_DEVICE_TYPE_IGPU` (refusing discrete GPUs). `igpu_native_bf16` and `igpu_native_f32` run in a PyTorch-free Python 3.11 environment (`requirements/igpu-native.txt`, 7 packages).

| Metric | Round 1 PyTorch Frontend (`ggml-ov`, `n=9`) | SovitsKit iGPU Native · SoVITS F32 (`n=9`) | SovitsKit iGPU Native · BF16 (`n=9`) |
| --- | --- | --- | --- |
| Configuration | PyTorch/ORT frontend + ggml-vulkan AR + OV SoVITS BF16 (serial) | Zero-PyTorch + ggml-vulkan AR + OV SoVITS F32 + OV BERT BF16 + pipeline overlap | Zero-PyTorch + ggml-vulkan AR + OV SoVITS BF16 + OV BERT BF16 + pipeline overlap |
| Process Ready (`startupMs`) | 6,833 ms | 2,584 ms | **2,580 ms** (-62.2%) |
| Cold Process-to-First-PCM (`startupMs + firstReq`) | 10,609 ms | 4,444 ms | **4,251 ms** (2.58 s ready + 1.67 s first req) |
| First Request (`firstReqFirstPcmMs`) | 3,777 ms | 1,860 ms | **1,671 ms** |
| **Warm TTFA P50 / P95** | 685.90 / 792.22 ms | 318.90 / 321.55 ms | **284.23 / 292.78 ms** (-58.6%) |
| **Warm TTFA Min / Max** | 666.81 / 833.98 ms | 316.82 / 322.34 ms | 281.93 / 293.73 ms |
| **Warm Total P50 / P95** | 1,441.37 / 1,625.67 ms | 1,139.25 / 1,141.73 ms | **976.15 / 989.13 ms** |
| Output Audio / Real-Time Factor | 5.40 s · 3.75× (RTF 0.2669) | 5.11 s · 4.49× (RTF 0.2230) | 5.11 s · **5.24×** (RTF 0.1910) |
| Cancel ACK Latency | 255.7 ms | 64.6 ms | **55.7 ms** |
| **Discrete GPU VRAM Δ / iGPU UMA** | 0 MiB dGPU / 175.1 MiB iGPU | **0 MiB dGPU** / 175.1 MiB iGPU | **0 MiB dGPU** / 175.1 MiB iGPU |
| Warm Process RSS | 3,703 MiB | 2,672 MiB | **2,498 MiB** (2.44 GiB) |
| Audio Parity (Tested Sample) | Log-Mel 0.99996 vs F32 (`9e58e88e`) | SoVITS F32 baseline (`d54be9a6`, 0 clipped) | Log-Mel 0.99994 vs F32 (`d746fc41`, 0 clipped) |

### Pure CPU Streaming (0 VRAM, AMD Ryzen 7 9700X 4 threads, `n=4` warm runs, 5.40 s output audio)

| Metric | Official GPT-SoVITS (CPU, `n=4`) | SovitsKit Pure CPU (`n=4`) | Delta |
| --- | --- | --- | --- |
| Process Ready (`startupMs`) | 5,241 ms | **4,743 ms** | -9.5% (-499 ms) |
| **Warm TTFA P50 / P95** | 1,946.2 / 2,029.2 ms (min 1,905.1 / max 2,041.3) | **1,595.5 / 1,713.9 ms** (FP32 BERT: 1,547.1 ms) | **-18.0%** (FP32: -20.5%) |
| Warm Total (`totalMs`) | 4,063.2 ms | **3,186.8 ms** (FP32 BERT: 3,181.1 ms) | -21.6% |
| Real-Time Factor (`1 / RTF`) | 1.33× (RTF 0.7524) | **1.69×** (RTF 0.5902) | +27.1% |
| Cancel ACK Latency | 192.4 ms | **182.6 ms** | -5.1% |
| Speaker Embedding (Warm) | 415.5 ms (2 calls) | **0 ms** (cached) | -415.5 ms |
| Warm RSS / VRAM | 4,450 MiB / 0 MiB | 4,281 MiB / 0 MiB | -169 MiB RSS |
| Waveform Correlation vs Official | 1.0000 (`d49c8de9`) | 0.9971 (BF16, `faaf552c`) / 1.0000 (FP32 correlation only; does not independently assert SHA-256 identity) | Zero acoustic quantization |

> To browse the **historical benchmark replay** and optionally run **local Live Lab synthesis** from a GitHub source checkout (the npm tarball does not include `demo/`, and the repo contains no sample WAVs), run `npm run build; node demo/server.mjs` and open `http://127.0.0.1:9890`.

---

## 2. Running Benchmarks & Privacy

Normal `synth` output contains timing, backend, and audio counts. Treat `bench` output as **private**: it records request text, local paths, and asset fingerprints. Full JSON, audio, and logs belong in ignored `.sovitskit/outputs/`.

```powershell
npm start -- bench --config sovitskit.local.json --text "早上好，今天也要打起精神。" --out .sovitskit/outputs/run --runs 20 --stream --check-cancel
```

`bench` starts one new Python worker, loads models, runs sequential requests (`--runs` 1..201), and optionally tests mid-request cancellation (`--check-cancel`). Keep `--stream` and non-stream experiments separate.

## 3. Metric Definitions

| Field | Definition |
| --- | --- |
| `startupMs` | Manager wall time from before `Session.start` to `ready`; includes path checks, child spawn, imports, model load, and TRT deserialization. |
| `loadMs` | Worker wall time from reading config to emitting `ready`. |
| `requestToFirstPcmMs` | Manager monotonic clock from sending a request to receiving the first non-empty PCM16 event (excludes JSON headers/`ready`; includes IPC/base64; not speaker playback onset). |
| `totalMs` | Same request origin to `done` after PCM writes (excludes final WAV header publication/copy). |
| `processStartToFirstPcmMs` | `startupMs + requestToFirstPcmMs`, applicable only to run 0. |
| `audioSeconds`, `rtf` | Actual PCM frames / sample rate; `(totalMs / 1000) / audioSeconds`. |
| `firstPcmBytes`, `firstPcmAudioSeconds` | Size and duration of the first decoded PCM chunk received by the SDK. |
| `speakerEmbeddingCalls/Ms`, `speakerEmbeddingCacheHits` | Wrapper count, synchronized wall time, and cache hits around `compute_embedding3`. |
| `accelerationRequested/Used` | Requested config mode vs actual backend executed (`none`, `cuda-graph`, `trt-speaker`, `trt-gpt`, `trt-gpt-sovits`, `speaker-cache`). |
| `accelerationSetupMs` | First-use acceleration setup and single-step TRT CUDA Graph capture included in that request; zero once reused. Does not include offline TRT build time. |
| `runtime.trtModules/torchModules` | Exact module split active in the worker (e.g. `gpt-transformer-prefill`, `gpt-transformer-step-24-layers`, `sovits-acoustic-encoder-core`, `sovits-flow-decoder`). |
| `runtime.g2pwDevice`, `onnxCpuOnly`, `bertDevice`, `bertCpuDtype` | Effective device/precision telemetry reported at `ready` (`bertCpuDtype` is `null` when `bertDevice === "cuda"`). |
| `runtime.trtGptLoadMs`, `trtSovitsLoadMs`, `trtSpeakerLoadMs` | Startup manifest validation, checksum check, and engine/context load times. Export/build times are stored separately in each engine's `manifest.json`. |
| `profile.trtGptPrefillCalls`, `trtGptStepCalls`, `trtGptGraphReplays`, `trtSovitsCalls` | Real TRT execution counts alongside separate `*FallbackCalls` counters. |
| Torch memory fields | `torchPeakAllocatedBytes`, `torchAllocatedDeltaBytes`, `torchAllocatedBytes`, `torchReservedBytes` (`null` on CPU). Reflect PyTorch allocator only, **not** total CUDA/TRT/ORT device VRAM. |

## 4. Scientific Comparison Discipline

- **Separate cold vs warm**: Fresh process is not a cold OS page cache; first request (reference prep, CUDA Graph capture, lazy init) is separate from warm prompt-cached requests. Use at least 5 warm runs (20+ for P95 stability) and report sample count.
- **Match all variables**: Keep reference audio/text, target text, language, `seed`, `topK`, `topP`, `temperature`, `cacheSpeaker`, and `retainCudaCache` identical across A/B runs. Record upstream commit, model SHA-256, package versions, thread count, and audio duration/hash.
- **Keep diagnostics out of latency distributions**: `SOVITSKIT_PROFILE=1`, `SOVITSKIT_TRACE_GPU_PHASES`, `SOVITSKIT_RECORD_IMPORTS`, and `SOVITSKIT_TRACE_TEXT=1` add synchronization or filesystem bookkeeping; never merge those runs into production timing claims.

## 5. External GPU VRAM Measurement

PyTorch allocator stats cannot observe TensorRT plans, CUDA runtime overhead, or ONNX Runtime allocations. Measure device memory externally with idle GPU background:

```powershell
nvidia-smi --query-gpu=timestamp,index,name,uuid,driver_version,memory.used --format=csv -lms 100 -f .sovitskit/outputs/gpu-samples.csv
```

Or use the repository helper `scripts/measure-gpu.ps1` (excluded from npm tarball), which automates pre-run idle baseline, 100 ms active sampling, post-exit recovery, and worker PID exit checks. Report `max(memory.used) - median(pre-run idle)` and warm steady-state delta in MiB, along with the sampling interval and WDDM limitations.
