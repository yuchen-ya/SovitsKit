# Performance & Measurement Protocol

## 1. Verified Reference Benchmarks (0.2.0)

Recorded on **NVIDIA GeForce RTX 5080 (16 GB) + AMD Ryzen 7 9700X (4 threads)** using **GPT-SoVITS V2ProPlus** (upstream commit `e91506f1fba265e1841617c3042a1573206a7351`), identical weights and reference audio, zero acoustic quantization (`zh`, `streaming=true`, `seed=9001`, `topK=5`, `topP=0.8`, `temperature=0.7`). All values match `demo/data.json`.

### GPU Streaming (20 warm runs, ~4.9 s output audio)

| Metric | Official GPT-SoVITS (CUDA) | SovitsKit Default (Tier A) | SovitsKit Low-VRAM (Tier B) |
| --- | --- | --- | --- |
| Configuration | PyTorch FP16 + G2PW CUDA FP32 + 24L BERT CUDA | 3-plan FP16 TRT + G2PW CPU FP32 + 22L BERT GPU FP16 | 3-plan FP16 TRT + G2PW CPU FP32 + 22L BERT CPU BF16 + async prefetch |
| Process Startup (`startupMs`) | 13,746 ms | 7,794 ms | 7,059 ms |
| First Request (`firstReqMs`) | 39,413 ms | 17,551 ms | 6,978 ms |
| Step CUDA Graph Setup | 0 ms | 29.0 ms | 32.6 ms |
| **Warm TTFA P50 / P95** | 166.3 ms / 192.4 ms | **68.1 ms / 74.8 ms** (-59.0%) | **87.7 ms / 91.1 ms** (-47.3%) |
| **Warm TTFA Min / Max** | 157.7 ms / 205.0 ms | 63.0 ms / 78.8 ms | 83.2 ms / 93.6 ms |
| **Warm Total P50 / P95** | 671.3 ms / 738.7 ms | **207.9 ms / 223.1 ms** (-69.0%) | **227.3 ms / 237.7 ms** (-66.1%) |
| Real-Time Factor (`1 / RTF`) | 7.27× (RTF 0.1376) | **23.86×** (RTF 0.0419) | **21.82×** (RTF 0.0458) |
| Cancel ACK Latency | 5.9 ms | **1.1 ms** | 1.8 ms |
| **Warm Resident VRAM Δ** | +3,315 MiB | **+1,414 MiB** (-57.3%) | **+751 MiB** (-77.3%) |
| Loaded Idle / Peak VRAM Δ | +2,850 / +3,315 MiB | +1,303 / +2,009 MiB | +693 / +1,132 MiB |
| Torch Allocated / Reserved | 1,390 / 1,740 MiB | 685.8 / 744.0 MiB | 104.1 / 134.0 MiB |
| Multi-Sentence (8.62 s audio) | — | 79.5 ms TTFA / 344.0 ms total (RTF 0.0399) | 90.8 ms TTFA / 354.6 ms total (RTF 0.0411) |
| Audio Parity (Log-Mel Cos) | 1.0000 (Baseline) | 0.9991 (bit-exact across runs) | 0.9991 (100% bit-exact to Tier A) |

### Pure CPU Streaming (0 VRAM, AMD Ryzen 7 9700X 4 threads, 5.40 s output audio)

| Metric | Official GPT-SoVITS (CPU) | SovitsKit Pure CPU | Delta |
| --- | --- | --- | --- |
| Process Startup (`startupMs`) | 5,241 ms | **4,743 ms** | -9.5% (-499 ms) |
| Warm TTFA (`requestToFirstPcmMs`) | 2,041.3 ms | **1,595.5 ms** (FP32 BERT: 1,547.1 ms) | -21.8% |
| Warm Total (`totalMs`) | 4,063.2 ms | **3,186.8 ms** (FP32 BERT: 3,181.1 ms) | -21.6% |
| Real-Time Factor (`1 / RTF`) | 1.33× (RTF 0.7524) | **1.69×** (RTF 0.5902) | +27.1% |
| Cancel ACK Latency | 192.4 ms | **182.6 ms** | -5.1% |
| Speaker Embedding (Warm) | 415.5 ms (2 calls) | **0 ms** (cached) | -415.5 ms |
| Warm RSS / VRAM | 4,450 MiB / 0 MiB | 4,281 MiB / 0 MiB | -169 MiB RSS |
| Waveform Correlation vs Official | 1.0000 (Baseline) | 0.9971 (BF16) / 1.0000 (FP32) | Lossless |

> To explore charts, VRAM breakdowns, audio comparisons, and run live streaming synthesis locally from the GitHub source checkout, run `npm run build; node demo/server.mjs` and open `http://127.0.0.1:9890`.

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
| `requestToFirstPcmMs` | Manager monotonic clock from sending a request to receiving the first non-empty PCM16 event (excludes JSON headers/`ready`; includes IPC/base64). |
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
