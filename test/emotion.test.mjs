// Protocol tests use synthetic PCM and an in-memory worker.
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { PassThrough } from 'node:stream';
import { createLocalServer, doctor, loadConfig, Session } from '../dist/index.js';
import { validateConfig } from '../dist/config.js';

test('native emotion references resolve from the config and doctor checks both storage forms', async t => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-emotion-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = resolve(dir, 'config.json');
  const raw = {
    schemaVersion: 1, backend: 'python', device: 'igpu', acceleration: 'ggml-ov-native',
    python: 'python.exe', stateDir: '.', threads: 4, timeoutMs: 1000,
    ggmlGptDirectory: 'gpt', ovSovitsDirectory: 'sovits', ovFrontendDirectory: 'frontend',
    fastFirstClause: true, ggmlDevice: 'cpu', referenceNativePath: 'default.npz',
    emotionReferences: { 高兴: 'happy', calm: 'calm.npz' },
  };
  await writeFile(path, JSON.stringify(raw));
  await mkdir(resolve(dir, 'happy'));
  await writeFile(resolve(dir, 'happy/manifest.json'), '{}');
  await writeFile(resolve(dir, 'calm.npz'), '');
  const config = await loadConfig(path);
  assert.deepEqual(config.emotionReferences, { 高兴: resolve(dir, 'happy'), calm: resolve(dir, 'calm.npz') });
  const checks = (await doctor(config)).filter(entry => entry.name.startsWith('emotionReferences/'));
  assert.deepEqual(checks.map(({ name, exists }) => [name, exists]), [
    ['emotionReferences/高兴/manifest.json', true],
    ['emotionReferences/高兴/reference_native.npz', false],
    ['emotionReferences/calm', true],
  ]);
  for (const emotionReferences of [[], { '': dir }, { 'a/b': dir }, { calm: 'relative.npz' }]) {
    assert.throws(() => validateConfig({ ...config, emotionReferences }), /emotionReferences/);
  }
  assert.throws(() => validateConfig({ ...config, acceleration: 'none' }), /emotionReferences/);
  assert.throws(() => validateConfig({ ...config, ggmlDevice: 'cuda' }), /ggmlDevice/);
  assert.throws(() => validateConfig({ ...config, fastFirstClause: 1 }), /fastFirstClause/);
  validateConfig({ ...config, fixedChunkFrames: 16 });
  for (const fixedChunkFrames of [9, 79, 12.5, '16']) {
    assert.throws(() => validateConfig({ ...config, fixedChunkFrames }), /fixedChunkFrames/);
  }
  assert.throws(() => validateConfig({ ...config, acceleration: 'none', fixedChunkFrames: 16 }), /fixedChunkFrames/);
});

function fixture(t, acceleration = 'ggml-ov-native') {
  const child = new EventEmitter();
  child.stdin = new PassThrough();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  child.stdin.once('finish', () => child.emit('close', 0, null));
  const commands = [];
  child.stdin.on('data', line => {
    const command = JSON.parse(line);
    commands.push(command);
    for (const data of ['AQI=', 'AwQ=']) {
      child.stdout.write(JSON.stringify({ event: 'pcm', id: command.id, sampleRate: 32000, data }) + '\n');
    }
    child.stdout.write(JSON.stringify({ event: 'done', id: command.id }) + '\n');
  });
  const session = new Session({
    stateDir: process.cwd(), threads: 1, timeoutMs: 1000, device: 'igpu', acceleration,
    emotionReferences: { 高兴: resolve('PRIVATE.npz') },
  }, child);
  t.after(() => session.close());
  return { session, commands };
}

test('SDK rejects malformed native inputs before dispatch and preserves plain text on other backends', async t => {
  const { session, commands } = fixture(t);
  const segments = [{ text: '你好。' }];
  for (const request of [
    { segments: [] }, { segments: Array(129).fill(segments[0]) }, { segments: [null] },
    { segments: [{ text: '  ' }] }, { segments: [{ text: 'a', referenceNativePath: 'other.npz' }] },
    { segments, text: 'a' }, { segments, emotion: '高兴' }, { segments, pauseMs: 0 },
    { text: 'a', emotion: 'toString' }, { text: 'a', emotion: '../other.npz' },
    ...[-1, 10001, 0.1, null, '1', false].map(pauseMs => ({ segments: [{ text: 'a', pauseMs }] })),
  ]) {
    assert.throws(() => session.synthesizeStream(request), /segments?|emotion|pauseMs|text/);
  }
  assert.equal(commands.length, 0);
  const legacy = fixture(t, 'ggml-ov');
  for (const request of [{ segments }, { text: 'a', emotion: '高兴' }, { text: 'a', pauseMs: 0 }]) {
    assert.throws(() => legacy.session.synthesizeStream(request), /ggml-ov-native/);
  }
  const stream = legacy.session.synthesizeStream({ text: '普通文本。' });
  for await (const chunk of stream) assert.equal(chunk.requestId, 1);
  assert.equal((await stream.completed).pcmBytes, 4);
  assert.equal(legacy.commands[0].text, '普通文本。');
});

test('HTTP validates labels privately and forwards segments in one PCM stream with generation parameters', async t => {
  const { session, commands } = fixture(t);
  const server = await createLocalServer(session, { port: 0 });
  t.after(() => server.close());
  const post = value => fetch(server.url + '/v1/audio/speech', { method: 'POST', body: JSON.stringify(value) });
  const segments = [{ text: '你好。', emotion: '高兴', pauseMs: 0 }, { text: '下次见。' }];
  for (const [body, reason] of [
    [{ segments, input: '重复' }, /segments/],
    [{ text: '你好。', pauseMs: 10001 }, /pauseMs/],
    [{ segments: [{ text: '你好。', emotion: 'PRIVATE.npz' }] }, /emotion/],
  ]) {
    const response = await post(body);
    assert.equal(response.status, 400);
    const { error } = await response.json();
    assert.match(error, reason);
    assert.doesNotMatch(error, /PRIVATE/);
  }
  const response = await post({ segments, language: 'zh', generation: { seed: 7, top_k: 3 } });
  assert.equal(response.status, 200);
  assert.deepEqual(new Uint8Array(await response.arrayBuffer()), Uint8Array.of(1, 2, 3, 4));
  assert.equal(commands.length, 1);
  const [request] = commands;
  assert.deepEqual(request.segments, segments);
  assert.equal(request.text, undefined);
  assert.equal(request.seed, 7);
  assert.equal(request.topK, 3);
  assert.equal(request.language, 'zh');
  assert.equal(request.streaming, true);
  const single = await post({ input: '早上好。', emotion: '高兴', pauseMs: 10000 });
  assert.equal(single.status, 200);
  await single.arrayBuffer();
  assert.equal(commands[1].text, '早上好。');
  assert.equal(commands[1].emotion, '高兴');
  assert.equal(commands[1].pauseMs, 10000);
});
