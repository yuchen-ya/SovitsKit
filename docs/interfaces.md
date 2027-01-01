# SDK, Configuration & Local HTTP Contract

`Session` manages one isolated Python worker holding one fixed model set and processes **one synthesis request at a time**. CPU, ordinary CUDA, and TensorRT modes share the exact same SDK, CLI, and HTTP interface. The optional voice library selects configurations by name. Each loaded voice uses an independent session.

## Voice library

The CLI scans `<root>/<name>/voice.json`. By default the root is `%LOCALAPPDATA%\SovitsKit\voices`. An explicit `--library DIR` takes precedence over `SOVITSKIT_VOICES_DIR`. Use only trusted local configs and runtimes. Voice names are exact and `default` is reserved.

- `voices add NAME --config FILE [--prepare-config FILE]` stores a resolved configuration snapshot. Referenced models and source recordings stay in place. Use `voices list`, `voices show NAME` and `doctor --voice NAME` to inspect it.
- `voices add-emotion NAME LABEL --ref DIRECTORY` binds existing native features. Alternatively, pass `--audio WAV --text TRANSCRIPT` and an optional `--language zh`. The exporter uses the registered or explicit `--prepare-config FILE` containing the trusted Python environment, upstream checkout and source weights for that voice. It requires a 3–10 second mono or stereo WAV. The runtime-only native config usually lacks those preparation assets.
- `voices remove-emotion NAME LABEL` drops only the mapping. `voices remove NAME` removes the selected voice.json, including its bindings. Both commands preserve reference files and model weights.
- `voices preview NAME` plays through Windows. Use `--out FILE` for silent file output. Add `--play` for saved playback. `synth --voice NAME --request FILE --out FILE` reads an SDK JSON request, including [segments](#reference-selection-and-pauses), and defaults to streaming. `--emotion` and `--pause-ms` are available alongside `--text` for native synthesis.
- `serve --voices --voice NAME --keep NAME,OTHER --voice-idle-ms 300000 --warmup` reads the voice library once. Restart this instance to pick up changes. Omit `--keep` for lazy loading. Unpinned workers retire after five minutes by default, or immediately at zero. Each resident model uses its own memory. The default voice is the first sorted name unless explicitly selected. Use `synth --server http://127.0.0.1:9879 --voice NAME --text "Hello." --language en --out hello.wav` to reuse the service. The CLI accepts only loopback HTTP origins. Playback starts after WAV creation.
- In library mode `POST /v1/audio/speech` accepts a registered `voice` at the top level. All segments use that voice. `GET /health` includes `defaultVoice` and `loadedVoices`. The service retains one active synthesis slot and the same queue or preemption policy. A single-session server continues to accept only the default voice.

```ts
import { VoiceLibrary, VoicePool } from 'sovitskit';

const library = new VoiceLibrary('./voices');
const pool = await VoicePool.start(await library.all(), { defaultVoice: '小雨', keep: ['小雨'] });
try {
  await pool.synthesize({ voice: '小雨', text: '你好。', streaming: true }, 'hello.wav');
} finally {
  await pool.close();
}
```

## Configuration (`sovitskit.local.json`)

Relative paths resolve from the configuration file's directory. `init` generates a portable relative-path template and ignores private state in `.gitignore`.

| Field | Type | Default / Requirement | Description |
| --- | --- | --- | --- |
| `schemaVersion` | `1` | Required | Schema version (must be `1`) |
| `backend` | `"python"` | Required | Runtime backend (must be `"python"`) |
| `device` | `"cpu" \| "cuda" \| "igpu"` | Required | Execution device; `cuda` never silently falls back to CPU; `igpu` isolates CUDA and enforces integrated GPU only |
| `acceleration` | `"none" \| "cuda-graph" \| "trt-speaker" \| "trt-gpt" \| "trt-gpt-sovits" \| "ggml-ov" \| "ggml-ov-native" \| "ov-cpu"` | `"none"` | Backend acceleration mode (`trt-*` / `cuda-graph` require `cuda`; `ggml-ov*` require `igpu`; `ov-cpu` supports `cpu` or `igpu`) |
| `trtGptDirectory` | `string` | Required for `trt-gpt` / `trt-gpt-sovits` | Directory containing `manifest.json` and `transformer.plan` |
| `trtSovitsDirectory` | `string` | Required for `trt-gpt-sovits` | Directory containing `manifest.json`, `encoder.plan`, and `flow_decoder.plan` |
| `trtSpeakerEngine` | `string` | Required for `trt-speaker` | Path to validated `speaker.plan` |
| `ggmlGptDirectory` | `string` | Required for `ggml-ov` / `ggml-ov-native` | Directory containing `manifest.json`, `weights.ggsv`, and (for native) `gpt_aux.npz` / optional `prefill.onnx` |
| `ggmlBinDirectory` | `string` | Optional (`SOVITSKIT_GGML_BIN_DIR`) | Directory containing `sovitskit_ggml_gpt.dll` and user-supplied `ggml-vulkan.dll` / `ggml*.dll` |
| `ovSovitsDirectory` | `string` | Required for `ggml-ov` / `ggml-ov-native` / `ov-cpu` | Directory containing `manifest.json`, `encoder.onnx`, `flow_decoder.onnx`, and (for native) `sovits_aux.npz`. The native worker also accepts `polyphase-ir` bundles with `encoder.{xml,bin}` and `flow_decoder.{xml,bin}` in place of the two ONNX files. |
| `ovFrontendDirectory` | `string` | Required for `ggml-ov-native` | Directory containing `manifest.json`, `bert_22l.{xml,bin}`, `vocab.txt`, `g2pw.{xml,bin}` |
| `referenceNativePath` | `string` | Required for `ggml-ov-native` | Path to `reference_native.npz` (or validated directory with `manifest.json`) |
| `emotionReferences` | `Record<string, string>` | Optional for `ggml-ov-native` | Local label to native reference directory or NPZ file. The worker preloads the map at startup. |
| `fastFirstClause` | `boolean` | `false` | For native streaming, use 21-frame blocks for the first clause and trim up to 100 ms of quiet lead. |
| `fixedChunkFrames` | integer 10–78 | unset | Use a fixed number of semantic frames per block in every native streaming clause. Overrides mute-based splitting and the 21-frame size. Lead trimming still follows `fastFirstClause`. Shorter blocks can change pronunciation and seams. Non-streaming requests ignore this setting. |
| `ggmlDevice` | `"igpu" \| "cpu"` | Follows `device` | Overrides the ggml AR backend. A CPU build of the backend is needed for CPU inference. |
| `autoTune` | `"eco" \| "balanced" \| "latency" \| false` | `"eco"` for native iGPU decoding | First launch measures local streaming and saves all three profiles under `stateDir/cache/igpu-tuning`. Automatic profiles keep AR on the iGPU, choose prefill and acoustic placement, cap threads at `ovThreads` or `threads`, and honor explicit `fixedChunkFrames`. Use `false` to pin manual settings. Explicit CPU decoding skips tuning. |
| `dynamicScheduling` | boolean | on for automatic native iGPU streams | Adjust first-block delivery and GPT/SoVITS overlap while streaming. With auto-tuning, pipeline overlap and no explicit stride, the first clause starts with 6, 6 and 12 frames before returning to the selected stride. Pinned profiles retain their block size. File output and non-streaming requests bypass it. |
| `ovSovitsDevice` / `ovSovitsPrecision` / `ovBertPrecision` | `"cpu" \| "gpu"` / `"bf16" \| "f32"` | `"cpu"` / `"bf16"` / `"bf16"` | OpenVINO execution device & precision hints for SoVITS and 22-layer BERT |
| `ovCacheDirectory` / `ovThreads` | `string` / `integer` | `stateDir/cache/openvino` / `threads` | OpenVINO compiled-model disk cache and inference thread count |
| `gptPrefillDevice` / `pipelineOverlap` | `"igpu" \| "cpu"` / `boolean` | `"igpu"` manually / `true` | CPU prefill uses OpenVINO with `prefill.onnx` for GGSV v1 or shared `weights.ggsv` for v2. Automatic tuning overrides the prefill setting. Overlap allows AR to run while SoVITS renders the previous block. |
| `g2pwDevice` | `"cpu" \| "cuda"` | `"cpu"` | G2PW polyphone model device; CPU FP32 saves ~1.18 GiB VRAM on CUDA |
| `bertDevice` | `"cpu" \| "cuda"` | Follows `device` | 22-layer pruned BERT device; `"cuda"` = Tier A default, `"cpu"` = Tier B low-VRAM (+751 MiB warm / +1,132 MiB peak) with automatic multi-sentence async prefetch |
| `bertCpuDtype` | `"bf16" \| "fp32"` | `"bf16"` | Precision when BERT runs on CPU |
| `cacheSpeaker` | `boolean` | `true` in `init` | Cache speaker embedding for fixed reference audio across requests |
| `retainCudaCache` | `boolean` | `true` on CUDA | Keep PyTorch CUDA allocator cache resident between requests |
| `trtCudaGraph` | `boolean` | `true` | Enable single-step CUDA Graph capture for TRT GPT AR |
| `referenceFeaturesDirectory` | `string` | Optional | Persistent reference feature cache directory inside `stateDir/cache` (see [reference-features.md](reference-features.md)) |
| `python` | `string` | Required | Path to independent Windows x64 CPython 3.11 executable |
| `source` | `string` | Required (optional in `ggml-ov-native`) | Dedicated upstream GPT-SoVITS copy inside `stateDir/runtimes` |
| `stateDir` | `string` | Required | Private state root (`.sovitskit`) |
| `models` | `{ gpt, sovits, bert, hubert }` | Required (optional in `ggml-ov-native`) | Paths to V2ProPlus weights and BERT/HuBERT directories |
| `reference` | `{ audio, text, language }` | Required (optional in `ggml-ov-native`) | Fixed reference WAV path, exact transcript, and language code (`"zh"`) |
| `threads` | `integer (1..64)` | `4` in `init` | `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `torch.set_num_threads` |
| `timeoutMs` | `integer (>= 1000)` | `600000` in `init` | IPC event timeout in milliseconds |

## TypeScript / Node.js SDK

```ts
import { Session, loadConfig } from 'sovitskit';

const session = await Session.start(await loadConfig('sovitskit.local.json'));
try {
  const controller = new AbortController();
  const stream = session.synthesizeStream(
    { text: '早上好。', language: 'zh', seed: 9001 },
    { signal: controller.signal },
  );
  console.log(stream.requestId);
  for await (const { pcm, sampleRate, channels, format, requestId } of stream) {
    // Each pcm is an owned Buffer: mono signed PCM16, little endian (s16le).
    // Await your audio sink here; preserve chunk order.
  }
  console.log(await stream.completed);
} finally {
  await session.close();
}
```

### Reference selection and pauses

For `ggml-ov-native`, configure `referenceNativePath` as usual. Add an optional label map such as `"emotionReferences": {"反问": "refs/ask", "平静": "refs/calm"}`. Paths resolve relative to the config file. Export all references for the same voice model. Each label selects a recording's precomputed features. Its effect on delivery depends on the recording and model. Only configured labels are accepted from clients.

The following JSON works as an SDK request or a `POST /v1/audio/speech` body.

```json
{
  "language": "zh",
  "segments": [
    {"text": "你听见了吗？", "emotion": "反问", "pauseMs": 600},
    {"text": "窗外下雨了。", "emotion": "平静", "pauseMs": 0}
  ]
}
```

Supply 1–128 segments in a single stream. Language and sampling options apply across the request. For a single segment, send `text` with optional `emotion` and `pauseMs` at the top level. Omit these fields and HTTP `input` when using `segments`. Omitting `emotion` restores the default reference on that segment.

`pauseMs` sets appended digital silence in integer milliseconds from 0 to 10000, including after the last segment. It replaces the default 300 ms after that segment. Internal `cut5` boundaries retain 300 ms. The model may also produce natural silence. Use 0 to suppress the added silence. The worker preserves the generated samples without pitch shifting or time stretching.

### Streaming & Cancellation Semantics

- `synthesizeStream(request, { signal })` defaults to `streaming: true`, immediately reserves the Session, and dispatches the request.
- Native iGPU streams estimate playback headroom from PCM delivery times. A player can call `stream.reportBufferedMs?.(milliseconds)` with its remaining playable audio, including frames scheduled on the device but not yet played. Use a finite, nonnegative value. HTTP players can report the same measurement when the PCM response includes `x-sovitskit-playback-id`. A new stream always gets a fresh ID, even when the client reuses its request ID. Without feedback the estimate stays active.
- With dynamic scheduling, `requestToFirstPcmMs` includes the protective hold. The timer is capped at 450 ms and may fire later under load. `metrics.profile` records `firstProducedMs` at the SDK input, `startHoldMs`, `earlyOverlap`, `serializedBlocks`, `playbackReports`, `playbackUnderruns` and, for multi-block streams, `minPlaybackBufferMs`. Negative headroom indicates a possible gap. Actual sound-card timing depends on the player.
- Consume the async iterator or call `return()`. Breaking out of `for await` calls `return()` and cancels the active request.
- Triggering `AbortSignal` or `session.cancel()` rejects the stream with `SynthesisCancelledError` (`error.name === 'AbortError'`), discards queued PCM, and keeps all models loaded for the next request. An already aborted signal dispatches nothing.
- **Backpressure**: The consumer queue buffers at most 2 PCM events before pausing worker stdout; slow sinks apply natural backpressure. Always drain the iterator before awaiting `stream.completed`.
- **WAV output**: `session.synthesize(request, outPath)` consumes the same stream into an exclusively created `.part` file, writes the WAV header on completion, publishes without overwriting existing files, and deletes `.part` on cancellation.
- **Lifecycle & Metrics**: `session.status` is `'ready' | 'failed' | 'closed'`. `session.runtimeInfo` exposes `device`, `bertDevice`, `bertCpuDtype`, `g2pwDevice`, `onnxCpuOnly`, `accelerationRequested`, `trtModules`, `torchModules`, `packages`, and load timings. `stream.completed` resolves to `Metrics`, including `requestToFirstPcmMs`, `totalMs`, `audioSeconds`, `rtf`, `chunks`, `accelerationUsed`, `fallbackReason`, `speakerEmbeddingCalls`/`CacheHits`, and CUDA allocator telemetry (`torchPeakAllocatedBytes`, `torchAllocatedDeltaBytes`, `torchAllocatedBytes`, `torchReservedBytes`; `null` on CPU). `session.close()` terminates the worker process; restart a failed Session explicitly.

### WASAPI playback

On Windows, install `requirements/playback.txt` in a Python 3.11 x64 environment on the **client**. Set `SOVITSKIT_PLAYER_PYTHON` to its executable. Use `voices preview NAME --wasapi` or `synth --server http://127.0.0.1:9879 --text "你好" --wasapi` for live playback. Add `--out FILE` to keep the original PCM as a WAV. Use `--player-python EXE` to override the environment variable. Without either setting the CLI uses the local synthesis Python, or `python` for HTTP. The existing WAV player (`--play`) and file-only output need no extra dependencies.

```ts
import { WasapiPlayer } from 'sovitskit';

// Reuse a started Session and one player across requests.
const player = new WasapiPlayer({ python: process.env.SOVITSKIT_PLAYER_PYTHON! });
try {
  await player.open();
  const controller = new AbortController();
  const { signal } = controller;
  const stream = session.synthesizeStream({ text: '早上好。', language: 'zh' }, { signal });
  // Call controller.abort() from the stop handler to cancel synthesis and playback.
  const played = await player.play(stream, { signal });
  console.log(played, await stream.completed);
} finally {
  await player.close();
}
```

`open()` preloads the helper. `play()` uses the default shared WASAPI output, resamples as needed, reports remaining playable audio and waits for the device clock to pass the last frame. Only one stream may play at a time. After cancellation, wait for rejection before replaying. The next call starts a fresh helper. The model stays loaded.

`startMs` measures from `play()` until the first device-clock receipt. It excludes any time spent waiting for HTTP headers before that call. `playedFrames` counts source frames at `sampleRate`, before conversion to `deviceRate`. `underruns` counts gaps followed by more source audio. A device failure rejects playback. The optional `volume` gain (0–1, default 1) only affects this player.

## Independent Loopback HTTP Service & Supervised Daemon

```powershell
# Basic single-session server (rejects concurrent requests with 409)
.\node_modules\.bin\sovitskit.cmd serve --config sovitskit.local.json --port 9879

# Supervised resident daemon with startup warmup, preemption, rotating log & named-pipe stop
.\node_modules\.bin\sovitskit.cmd serve --config sovitskit.local.json --port 9879 `
  --supervised --warmup --busy-policy preempt `
  --log-file .sovitskit/logs/service.log --control-file .sovitskit/service.control.json
.\node_modules\.bin\sovitskit.cmd serve-stop --control-file .sovitskit/service.control.json
```

Default bind is `127.0.0.1:9879`; only loopback hosts (`127.0.0.1`, `::1`, `localhost`) are accepted. SDK callers can wrap a config with `SupervisedSession.start(config, options)` (auto-warmup + crash recovery) and pass it to `createLocalServer(session, { port: 0, busyPolicy: 'reject' | 'queue' | 'preempt', queueCapacity })`. Windows background logon service management is provided in `scripts/service-windows.ps1` (`install` / `start` / `stop` / `status` / `logs` / `uninstall`).

| Endpoint | Contract |
| --- | --- |
| `GET /health` | Returns `200` (`ready`) or `503` (starting/recovering/unavailable/closing) with `{ status, busy, requestId, model: "default", queueCapacity, busyPolicy, backend, supervisor }`. Omits filesystem paths and raw worker errors. |
| `POST /v1/audio/speech` | Streams raw mono S16LE PCM (`content-type: audio/pcm`). Accepts `input` or `text`, or native [segments](#reference-selection-and-pauses), `model: "default"`, `voice: "default"`, `response_format: "pcm"`, `language`, `request_id`, and sampling fields (`seed`, `top_k`, `top_p`, `temperature` at top level or inside `generation`). |
| `POST /v1/audio/cancel` | `{ "request_id": "..." }`; cancels only if the active request matches and returns `{ request_id, cancelled }`. |
| `POST /v1/audio/playback` | Send `{ "playback_id": "<x-sovitskit-playback-id>", "buffered_ms": 840 }` during active synthesis. Accepted range is 0–60000 ms. Returns 204 on success, 409 for expired IDs and 400 for invalid values. This request never occupies or preempts the synthesis slot. `/health` shows the previous stream's accepted sample count in `backend.lastPlayback.reports`. |

### HTTP Operational Rules

- **Response headers**: `x-request-id`, `x-tts-request-id`, `x-tts-sample-rate`, `x-tts-sample-format: s16le`, `x-tts-channels: 1` (emitted with the first validated PCM chunk). Network reads may split 2-byte samples; clients should carry any trailing odd byte to the next read.
- **Concurrency & limits**: Controlled by `--busy-policy`: `reject` (default, returns `409`), `queue` (bounded FIFO up to `--queue-capacity`), or `preempt` (cancels active utterance cleanly and serves newest request). JSON bodies are capped at 64 KiB. `request_id` must match `/^[A-Za-z0-9_.:-]{1,128}$/`. Non-streaming mode, `speed !== 1`, unknown `model`/`voice`, and MP3/WAV transcoding are rejected with `400`.
- **Disconnect & security**: Client disconnect cancels the active request (if headers were already sent, the response stream terminates as partial audio). Only loopback `Host` headers and same-origin requests are accepted. Set `SOVITSKIT_WORKER_STDERR=1` explicitly for private diagnostic stderr forwarding; worker environment strips unrelated tokens and proxy credentials.
