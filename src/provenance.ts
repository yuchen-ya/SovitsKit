import { createReadStream } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { UPSTREAM_COMMIT, type Config } from './config.js';
export async function fingerprint(c: Config) {
  const files = { gpt: c.models.gpt, sovits: c.models.sovits, reference: c.reference.audio, ttsSource: resolve(c.source, 'GPT_SoVITS/TTS_infer_pack/TTS.py'), accelerationSelector: resolve(c.source, 'tools/acceleration.py'), accelerationAdapter: resolve(c.source, 'GPT_SoVITS/Accel/adapter.py'), graphRunner: resolve(c.source, 'GPT_SoVITS/Accel/PyTorch/AR/runner.py'), graphBackend: resolve(c.source, 'GPT_SoVITS/Accel/PyTorch/AR/backends/torch_static_cuda_graph.py') };
  const hashes = await Promise.all(Object.entries(files).map(async ([name, path]) => {
    const hash = createHash('sha256'); let bytes = 0;
    for await (const chunk of createReadStream(path)) { hash.update(chunk); bytes += chunk.length; }
    return { name, path, bytes, sha256: hash.digest('hex') };
  }));
  return { expectedUpstreamCommit: UPSTREAM_COMMIT, files: hashes };
}
