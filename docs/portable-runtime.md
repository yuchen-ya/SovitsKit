# Optional Windows Local Portable Kit

This is an optional local-reuse path for staging an existing, user-prepared Python runtime alongside the code-only kit. The standard npm SDK, CLI, and HTTP service can point directly to any independent Python 3.11 environment without using this tool. Start with [developer setup](developer-setup.md) and [models](models.md).

`portable/` provides five launchers (`prepare.cmd`, `start.cmd`, `stop.cmd`, `doctor.cmd`, `verify.cmd`) while retaining the npm SDK, CLI, and loopback HTTP service. It is a **local assembly workflow**, not an installer or redistribution grant for third-party runtimes.

## 1. Directory Layout & Assembly

```text
portable-unit/
  python/                     # staged independent Windows x64 Python 3.11 runtime
  runtime-files.sha256.json   # complete interpreter inventory
  kit/                        # extracted code-only artifact
    portable/                 # launchers
    dist/                     # compiled SDK & CLI
    python/                   # SovitsKit bridge scripts (not an interpreter)
    node/node.exe             # optional local Node.js import
    sovitskit.local.json      # generated relative-path config (private)
    local-components.json     # observed package versions & license/origin status
    local-files.sha256.json   # imported source/models/plans/config SHA-256
    state/
      runtimes/               # dedicated upstream GPT-SoVITS copy
      models/                 # explicit private model & reference imports
      engines/                # optional device-bound TensorRT plans (.plan + manifest)
      cache/                  # rebuildable CUDA driver JIT / reference cache
      service.local.json      # active service control record
```

Stage an existing Python runtime once with `scripts/stage-runtime.mjs` (or reuse an already verified tree in place):

```powershell
# 1. Stage Python once into a new unit directory
node scripts/stage-runtime.mjs <SOURCE_PYTHON_DIR> ./portable-unit

# 2. Build the small code-only kit from the npm allowlist
npm run portable:build -- ./portable-unit/kit

# 3. Inside portable-unit/kit, import assets from an authorized local config
cd ./portable-unit/kit
node portable/kit.mjs prepare --from ../authorized-config.local.json --python ../python/python.exe
# Optional: --node <path-to-node.exe> --inventory <runtime-audit.json>
.\portable\doctor.cmd
.\portable\verify.cmd
.\portable\start.cmd
```

- `prepare` never overwrites an existing `state/` or config; `--from` is read-only.
- Only explicit model, reference, and plan files are imported (intermediate `.onnx` exports and experiment outputs are skipped). Selected `device`, `acceleration`, `g2pwDevice`, `bertDevice`, and `bertCpuDtype` settings are preserved.
- `start.cmd` runs in the foreground (default `http://127.0.0.1:9879`, override with `--port`). Stop cleanly with `stop.cmd` (random-token local named pipe) or `Ctrl+C`; wait for the worker to exit before removing a stale `state/service.local.json`.

## 2. Integrity, Compatibility & Redistribution Boundaries

- **Integrity**: `verify.cmd` checks `core-files.sha256.json`, `local-files.sha256.json`, and the sibling `runtime-files.sha256.json` against modified files, unexpected files, symlinks, and escaped paths. Startup does not re-hash the full interpreter tree on every launch.
- **TRT Compatibility**: Standard TensorRT plans (`transformer.plan`, `encoder.plan`, `flow_decoder.plan`, optional `speaker.plan`) remain bound to OS/architecture, GPU UUID/capability, TensorRT version, and model/exporter hashes. Moving to another machine requires rebuilding plans locally or falling back to ordinary CUDA (see [engine-compatibility.md](engine-compatibility.md)).
- **Redistribution Gate**: Never package or upload a private assembled `portable-unit/` (containing `python/`, `state/`, `node/`, models, audio, or logs) as an open-source release. Full file hashes prove local integrity only—they do not grant redistribution rights for CPython, Node.js, NVIDIA CUDA/cuDNN/TensorRT, fastText (`CC BY-SA 3.0`), or user model weights. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
