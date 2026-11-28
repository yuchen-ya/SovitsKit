# Optional Persistent Reference Features

Leave `referenceFeaturesDirectory` unset for default behavior (in-process prompt and speaker caching). To reuse fixed reference audio features across **separate processes**, point `referenceFeaturesDirectory` to a new directory inside `stateDir/cache`:

```json
{
  "referenceFeaturesDirectory": ".sovitskit/cache/reference/my-voice-v1"
}
```

## How It Works

- Relative paths resolve from the configuration file. On the first request, SovitsKit runs normal reference preparation and writes an immutable, checksum-validated artifact (bounded to 64 MiB). Later processes load this artifact directly into the prompt cache.
- Only reference audio features are persisted—never target text, output audio, or extra models. The artifact lives inside private `.sovitskit/cache/` and is excluded from Git/npm.
- CPU deserialization verifies SHA-256 before loading with `weights_only=True`. Existing directories are never overwritten; pick a new versioned path to rebuild deliberately.

## Identity Validation & Fallback

The cache identity binds reference audio, SoVITS/HuBERT weights, reference preprocessing source, helper implementation, library versions, OS/architecture, device/GPU UUID, precision/numerical policy, and the initial Torch CPU RNG state (restoring post-reference CPU RNG state on a hit so downstream sampling stays aligned).

- Identity mismatch, missing validation, or corrupted data falls back cleanly to normal reference computation with a recorded reason.
- GPU OOM or CUDA execution errors propagate as fatal resource failures so the Session exits cleanly instead of silently switching to CPU.

## Metrics (`metrics.referenceFeatures`)

Reports `{ status, identityMs, buildMs, loadMs, reason }` where `status` is `built`, `hit`, `session-reuse`, `rejected`, or `bypass`:

- `identityMs`: fingerprinting and validation time.
- `loadMs`: artifact deserialization time.
- `buildMs`: **artifact serialization and round-trip verification only** (does not include neural HuBERT/speaker preparation; measure total first-request cost via `requestToFirstPcmMs`).
