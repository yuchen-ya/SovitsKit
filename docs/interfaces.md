# SDK, Configuration & Local HTTP Contract

`Session` manages one isolated Python worker holding one fixed model set and processes **one synthesis request at a time**. CPU, ordinary CUDA, and TensorRT modes share the exact same SDK, CLI, and HTTP interface. There are no roles, chat histories, or multi-voice registries in the core.

## Configuration (`sovitskit.local.json`)

Relative paths resolve from the configuration file's directory. `init` generates a portable relative-path template and ignores private state in `.gitignore`.

| Field | Type | Default / Requirement | Description |
| --- | --- | --- | --- |
| `schemaVersion` | `1` | Required | Schema version (must be `1`) |
| `backend` | `"python"` | Required | Runtime backend (must be `"python"`) |
| `device` | `"cpu" \| "cuda"` | Required | Execution device; CUDA is never silently downgraded to CPU |
| `acceleration` | `"none" \| "cuda-graph" \| "trt-speaker" \| "trt-gpt" \| "trt-gpt-sovits"` | `"none"` | Optional GPU acceleration (requires `device: "cuda"`) |
| `trtGptDirectory` | `string` | Required for `trt-gpt` / `trt-gpt-sovits` | Directory containing `manifest.json` and `transformer.plan` |
| `trtSovitsDirectory` | `string` | Required for `trt-gpt-sovits` | Directory containing `manifest.json`, `encoder.plan`, and `flow_decoder.plan` |
| `trtSpeakerEngine` | `string` | Required for `trt-speaker` | Path to validated `speaker.plan` |
| `g2pwDevice` | `"cpu" \| "cuda"` | `"cpu"` | G2PW polyphone model device; CPU FP32 is lossless and saves ~1.18 GiB VRAM |
| `bertDevice` | `"cpu" \| "cuda"` | Follows `device` | 22-layer pruned BERT device; `"cuda"` = Tier A default, `"cpu"` = Tier B low-VRAM (+751 MiB) with automatic multi-sentence async prefetch |
| `bertCpuDtype` | `"bf16" \| "fp32"` | `"bf16"` | Precision when BERT runs on CPU (`"fp32"` matches official CPU bit-for-bit) |
| `cacheSpeaker` | `boolean` | `true` in `init` | Cache speaker embedding for fixed reference audio across requests |
| `retainCudaCache` | `boolean` | `true` on CUDA | Keep PyTorch CUDA allocator cache resident between requests |
| `trtCudaGraph` | `boolean` | `true` | Enable single-step CUDA Graph capture for TRT GPT AR |
| `referenceFeaturesDirectory` | `string` | Optional | Persistent reference feature cache directory inside `stateDir/cache` (see [reference-features.md](reference-features.md)) |
| `python` | `string` | Required | Path to independent Windows x64 CPython 3.11 executable |
| `source` | `string` | Required | Dedicated upstream GPT-SoVITS copy inside `stateDir/runtimes` |
| `stateDir` | `string` | Required | Private state root (`.sovitskit`) |
| `models` | `{ gpt, sovits, bert, hubert }` | Required | Paths to V2ProPlus weights and BERT/HuBERT directories |
| `reference` | `{ audio, text, language }` | Required | Fixed reference WAV path, exact transcript, and language code (`"zh"`) |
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

### Streaming & Cancellation Semantics

- `synthesizeStream(request, { signal })` defaults to `streaming: true`, immediately reserves the Session, and dispatches the request.
- Consume the async iterator or call `return()`. Breaking out of `for await` calls `return()` and cancels the active request.
- Triggering `AbortSignal` or `session.cancel()` rejects the stream with `SynthesisCancelledError` (`error.name === 'AbortError'`), discards queued PCM, and keeps all models loaded for the next request. An already aborted signal dispatches nothing.
- **Backpressure**: The consumer queue buffers at most 2 PCM events before pausing worker stdout; slow sinks apply natural backpressure. Always drain the iterator before awaiting `stream.completed`.
- **WAV output**: `session.synthesize(request, outPath)` consumes the same stream into an exclusively created `.part` file, writes the WAV header on completion, publishes without overwriting existing files, and deletes `.part` on cancellation.
- **Lifecycle & Metrics**: `session.status` is `'ready' | 'failed' | 'closed'`. `session.runtimeInfo` exposes `device`, `bertDevice`, `bertCpuDtype`, `g2pwDevice`, `onnxCpuOnly`, `accelerationRequested`, `trtModules`, `torchModules`, `packages`, and load timings. `stream.completed` resolves to `Metrics`, including `requestToFirstPcmMs`, `totalMs`, `audioSeconds`, `rtf`, `chunks`, `accelerationUsed`, `fallbackReason`, `speakerEmbeddingCalls`/`CacheHits`, and CUDA allocator telemetry (`torchPeakAllocatedBytes`, `torchAllocatedDeltaBytes`, `torchAllocatedBytes`, `torchReservedBytes`; `null` on CPU). `session.close()` terminates the worker process; restart a failed Session explicitly.

## Independent Loopback HTTP Service

```powershell
.\node_modules\.bin\sovitskit.cmd serve --config sovitskit.local.json --port 9879
```

Default bind is `127.0.0.1:9879`; only loopback hosts (`127.0.0.1`, `::1`, `localhost`) are accepted. SDK callers can invoke `createLocalServer(session, { port: 0 })` for an ephemeral port (its `close()` stops HTTP and cancels any active request; the caller still closes `session`).

| Endpoint | Contract |
| --- | --- |
| `GET /health` | Returns `200` (`ready`) or `503` (unavailable/closing) with `{ status, busy, requestId, model: "default", queueCapacity: 0, backend }`. Omits filesystem paths and raw worker errors. |
| `POST /v1/audio/speech` | Streams raw mono S16LE PCM (`content-type: audio/pcm`). Accepts `input` or `text`, `model: "default"`, `voice: "default"`, `response_format: "pcm"`, `language`, `request_id`, and sampling fields (`seed`, `top_k`, `top_p`, `temperature` at top level or inside `generation`). |
| `POST /v1/audio/cancel` | `{ "request_id": "..." }`; cancels only if the active request matches and returns `{ request_id, cancelled }`. |

### HTTP Operational Rules

- **Response headers**: `x-request-id`, `x-tts-request-id`, `x-tts-sample-rate`, `x-tts-sample-format: s16le`, `x-tts-channels: 1` (emitted with the first validated PCM chunk). Network reads may split 2-byte samples; clients should carry any trailing odd byte to the next read.
- **Concurrency & limits**: Zero wait queue — concurrent requests return `409`. JSON bodies are capped at 64 KiB. `request_id` must match `/^[A-Za-z0-9_.:-]{1,128}$/`. Non-streaming mode, `speed !== 1`, arbitrary `model`/`voice`, and MP3/WAV transcoding are rejected with `400`.
- **Disconnect & security**: Client disconnect cancels the active request (if headers were already sent, the response stream terminates as partial audio). Only loopback `Host` headers and same-origin requests are accepted. Set `SOVITSKIT_WORKER_STDERR=1` explicitly for private diagnostic stderr forwarding; worker environment strips unrelated tokens and proxy credentials.
