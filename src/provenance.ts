import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { UPSTREAM_COMMIT, type Config } from './config.js';

export async function fingerprint(c: Config) {
  let files: Record<string, string>;
  if (c.acceleration === 'ggml-ov-native') {
    files = {};
    if (c.ggmlGptDirectory) {
      files.ggmlGptManifest = resolve(c.ggmlGptDirectory, 'manifest.json');
    }
    if (c.ovSovitsDirectory) {
      files.ovSovitsManifest = resolve(c.ovSovitsDirectory, 'manifest.json');
    }
    if (c.ovFrontendDirectory) {
      files.ovFrontendManifest = resolve(c.ovFrontendDirectory, 'manifest.json');
    }
    if (c.referenceNativePath) {
      const refStat = await stat(c.referenceNativePath).catch(() => null);
      if (refStat?.isDirectory()) {
        files.referenceNativeManifest = resolve(c.referenceNativePath, 'manifest.json');
      } else {
        files.referenceNative = c.referenceNativePath;
      }
    }
  } else {
    const source = c.source ?? '';
    const models = c.models ?? { gpt: '', sovits: '', bert: '', hubert: '' };
    const reference = c.reference?.audio ?? '';
    files = {
      gpt: models.gpt,
      sovits: models.sovits,
      reference,
      ttsSource: resolve(source, 'GPT_SoVITS/TTS_infer_pack/TTS.py'),
      accelerationSelector: resolve(source, 'tools/acceleration.py'),
      accelerationAdapter: resolve(source, 'GPT_SoVITS/Accel/adapter.py'),
      graphRunner: resolve(source, 'GPT_SoVITS/Accel/PyTorch/AR/runner.py'),
      graphBackend: resolve(source, 'GPT_SoVITS/Accel/PyTorch/AR/backends/torch_static_cuda_graph.py'),
    };
  }
  const hashes = await Promise.all(Object.entries(files).map(async ([name, path]) => {
    const hash = createHash('sha256'); let bytes = 0;
    for await (const chunk of createReadStream(path)) { hash.update(chunk); bytes += chunk.length; }
    return { name, path, bytes, sha256: hash.digest('hex') };
  }));
  return { expectedUpstreamCommit: UPSTREAM_COMMIT, files: hashes };
}
