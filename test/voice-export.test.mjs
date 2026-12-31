// No interpreter, model, audio device or network required.
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { EventEmitter } from 'node:events';
import { mkdirSync, writeFileSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import { exportVoiceReference } from '../dist/voice-export.js';

async function fixture(t) {
  const root = await mkdtemp(join(tmpdir(), 'sovitskit-export-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = join(root, 'prepare.json');
  const audio = join(root, '参考.wav');
  const out = join(root, 'references', '高兴');
  await writeFile(audio, '');
  await writeFile(config, JSON.stringify({
    schemaVersion: 1, backend: 'python', device: 'igpu', threads: 4, timeoutMs: 60000,
    python: 'python.exe', source: 'upstream', stateDir: 'service',
    models: { gpt: 'voice.ckpt', sovits: 'voice.pth', bert: 'bert', hubert: 'hubert' },
  }));
  return { root, config, audio, out };
}

test('rejects invalid references and existing output before launching Python', async t => {
  const { config, audio, out } = await fixture(t);
  await assert.rejects(exportVoiceReference(config, audio, ' ', 'zh', out), /text/);
  await assert.rejects(exportVoiceReference(config, audio, '啊', 'unknown', out), /language/);
  await assert.rejects(exportVoiceReference(config, config, '啊', 'zh', out), /WAV/);
  await assert.rejects(exportVoiceReference(config, audio, '啊', 'zh', out), /Missing local preparation assets.*g2pw/);
  assert.deepEqual(await readdir(dirname(out)), []);
  await mkdir(out);
  await assert.rejects(exportVoiceReference(config, audio, '啊', 'zh', out), /existing/);
});

test('publishes only a successful CPU reference and removes temporary state after failure', async t => {
  const { root, config, audio, out } = await fixture(t);
  const upstream = join(root, 'upstream', 'GPT_SoVITS');
  for (const name of ['bert', 'hubert']) await mkdir(join(root, name));
  for (const file of [
    'python.exe', 'voice.ckpt', 'voice.pth', 'upstream/LICENSE',
    'upstream/GPT_SoVITS/TTS_infer_pack/TTS.py', 'upstream/GPT_SoVITS/text/G2PWModel/g2pW.onnx',
    'upstream/GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin',
    'upstream/GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt',
  ]) {
    await mkdir(dirname(join(root, file)), { recursive: true });
    await writeFile(join(root, file), '');
  }
  let exitCode = 1;
  t.mock.method(childProcess, 'spawn', (python, args, { cwd, env }) => {
    assert.equal(python, join(root, 'python.exe'));
    assert.equal(cwd, dirname(upstream));
    assert.equal(env.CUDA_VISIBLE_DEVICES, '');
    assert.equal(env.HF_HUB_OFFLINE, '1');
    assert.equal(env.HTTPS_PROXY, undefined);
    const child = new EventEmitter();
    child.stdin = new PassThrough();
    child.stdin.once('data', data => {
      const request = JSON.parse(data);
      assert.deepEqual(request.reference, { audio, text: '你好。', language: 'zh' });
      assert.equal(request.models.sovits, join(root, 'voice.pth'));
      assert.equal(request.device, 'cpu');
      assert.equal(request.stateDir, env.TEMP);
      assert.notEqual(request.stateDir, join(root, 'service'));
      const stage = join(request.stateDir, 'reference');
      mkdirSync(stage);
      writeFileSync(join(stage, 'reference_native.npz'), '');
      if (!exitCode) writeFileSync(join(stage, 'manifest.json'), '{}');
      child.emit('close', exitCode);
    });
    return child;
  });
  const run = () => exportVoiceReference(config, audio, '你好。', 'zh', out);
  await assert.rejects(run(), /export failed/);
  assert.deepEqual(await readdir(dirname(out)), []);
  exitCode = 0;
  await run();
  assert.deepEqual(await readdir(dirname(out)), ['高兴']);
  assert.deepEqual((await readdir(out)).sort(), ['manifest.json', 'reference_native.npz']);
});
