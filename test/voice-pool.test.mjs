// In-memory worker protocol only. No model, audio device, or resident service is used.
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { createLocalServer, Session } from '../dist/index.js';
import { VoicePool } from '../dist/voice-pool.js';

function fixture() {
  const configs = new Map(['甲', '乙'].map(name => [name, {
    name, device: 'igpu', acceleration: 'ggml-ov-native',
    stateDir: process.cwd(), threads: 1, timeoutMs: 1000,
    emotionReferences: name === '甲' ? { 高兴: 'PRIVATE.npz' } : {},
  }]));
  const loads = [], closed = [], commands = [];
  async function factory(config) {
    loads.push(config.name);
    const child = new EventEmitter();
    child.stdin = new PassThrough();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.stdin.once('finish', () => { closed.push(config.name); child.emit('close', 0, null); });
    child.stdin.on('data', line => {
      const command = JSON.parse(line);
      commands.push({ name: config.name, command });
      const send = event => child.stdout.write(JSON.stringify({ id: command.id ?? command.cancel, ...event }) + '\n');
      if (command.cancel) return send({ event: 'cancelled' });
      send({ event: 'pcm', data: config.name === '甲' ? 'AQI=' : 'AwQ=', sampleRate: 32000 });
      if (command.text !== 'hold') send({ event: 'done' });
    });
    return new Session(config, child);
  }
  return { configs, factory, loads, closed, commands };
}

async function consume(stream) {
  const pcm = [];
  for await (const chunk of stream) {
    assert.equal(chunk.requestId, stream.requestId);
    pcm.push(...chunk.pcm);
  }
  assert.equal((await stream.completed).requestId, stream.requestId);
  return pcm;
}

test('only keep is preloaded, busy voices survive expiry, idle voices close and reload', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { configs, factory, loads, closed } = fixture();
  const pool = await VoicePool.start(configs, { factory, keep: ['甲'], defaultVoice: '乙', idleMs: 50 });
  t.after(() => pool.close());
  assert.deepEqual(loads, ['甲']);
  assert.deepEqual(await consume(pool.synthesizeStream({ text: 'hi' })), [3, 4]);
  t.mock.timers.tick(40);
  const held = pool.synthesizeStream({ voice: '乙', text: 'hold' });
  await held.next();
  t.mock.timers.tick(100);
  assert.deepEqual(pool.loadedVoices, ['甲', '乙']);
  assert.throws(() => pool.synthesizeStream({ voice: '甲', text: 'hi' }), /busy/);
  await held.return();
  await assert.rejects(held.completed, { name: 'AbortError' });
  t.mock.timers.tick(50);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(closed, ['乙']);
  assert.deepEqual(await consume(pool.synthesizeStream({ voice: '甲', text: 'hi' })), [1, 2]);
  assert.deepEqual(await consume(pool.synthesizeStream({ voice: 'default', text: 'hi' })), [3, 4]);
  assert.deepEqual(loads, ['甲', '乙', '乙']);
  await pool.close();
  assert.deepEqual(closed.sort(), ['乙', '乙', '甲'].sort());
});

test('abort during cold start frees the slot, reuses the pending load and never dispatches stale text', async t => {
  const { configs, factory, commands } = fixture();
  const gate = Promise.withResolvers();
  let starts = 0;
  const pool = await VoicePool.start(configs, {
    factory: async config => { starts++; await gate.promise; return factory(config); },
  });
  t.after(() => { gate.resolve(); return pool.close(); });
  const controller = new AbortController();
  const first = pool.synthesizeStream({ text: 'stale' }, { signal: controller.signal });
  controller.abort();
  await assert.rejects(first.next(), { name: 'AbortError' });
  await assert.rejects(first.completed, { name: 'AbortError' });
  const retry = pool.synthesizeStream({ text: 'retry' });
  gate.resolve();
  assert.deepEqual(await consume(retry), [1, 2]);
  assert.equal(starts, 1);
  assert.deepEqual(commands.map(entry => entry.command.text), ['retry']);
});

test('failed preload cleans up prior supervised workers and failed lazy starts are retryable', async t => {
  const { configs, factory, closed, commands } = fixture();
  let available = false;
  async function create(config) {
    if (config.name === '乙' && !available) throw new Error('load failed');
    return factory(config);
  }
  await assert.rejects(VoicePool.start(configs, {
    factory: create, keep: ['甲', '乙'], supervised: true, warmup: true,
  }), /load failed/);
  assert.deepEqual(closed, ['甲']);
  assert.equal(commands.length, 1);
  const pool = await VoicePool.start(configs, { factory: create });
  t.after(() => pool.close());
  await assert.rejects(consume(pool.synthesizeStream({ voice: '乙', text: 'hi' })), /load failed/);
  available = true;
  assert.deepEqual(await consume(pool.synthesizeStream({ voice: '乙', text: 'hi' })), [3, 4]);
});

test('cancel waits for the slot and file synthesis uses the selected worker without a second stream', async t => {
  const { configs, factory, closed } = fixture();
  const writes = [];
  const pool = await VoicePool.start(configs, {
    idleMs: 0,
    factory: async config => {
      const session = await factory(config);
      session.synthesize = async (request, path) => {
        writes.push({ name: config.name, request, path });
        return { requestId: 1 };
      };
      return session;
    },
  });
  t.after(() => pool.close());
  const held = pool.synthesizeStream({ text: 'hold' });
  await held.next();
  assert.equal(await pool.cancel(), true);
  const metrics = await pool.synthesize({ voice: '乙', text: 'ok' }, 'test.wav');
  assert.equal(metrics.requestId, 2);
  assert.deepEqual(writes, [{ name: '乙', request: { text: 'ok' }, path: 'test.wav' }]);
  await pool.close();
  assert.deepEqual(closed, ['甲', '乙']);
});

test('HTTP validates the selected voice before preemption, switches workers and keeps paths private', async t => {
  const { configs, factory, loads, commands } = fixture();
  const pool = await VoicePool.start(configs, { factory });
  const server = await createLocalServer(pool, { port: 0, busyPolicy: 'preempt' });
  t.after(async () => { await server.close(); await pool.close(); });
  const post = body => fetch(server.url + '/v1/audio/speech', { method: 'POST', body: JSON.stringify(body) });
  const held = await post({ text: 'hold', emotion: '高兴' });
  const reader = held.body.getReader();
  assert.deepEqual((await reader.read()).value, Uint8Array.of(1, 2));
  for (const invalid of [{ voice: '../PRIVATE' }, { voice: null }, { voice: '乙', emotion: '高兴' }]) {
    const response = await post({ text: 'hi', ...invalid });
    assert.equal(response.status, 400);
    assert.doesNotMatch(await response.text(), /PRIVATE/);
  }
  assert.deepEqual(loads, ['甲']);
  assert.equal(commands.length, 1);
  const switched = await post({ voice: '乙', segments: [{ text: 'hi' }] });
  assert.equal(switched.status, 200);
  assert.deepEqual(new Uint8Array(await switched.arrayBuffer()), Uint8Array.of(3, 4));
  await assert.rejects(reader.read());
  assert.equal(commands[1].command.cancel, 1);
  assert.equal(commands[2].command.voice, undefined);
  assert.deepEqual(commands[2].command.segments, [{ text: 'hi' }]);
  const health = await (await fetch(server.url + '/health')).json();
  assert.equal(health.defaultVoice, '甲');
  assert.deepEqual(health.loadedVoices, ['甲', '乙']);
  assert.doesNotMatch(JSON.stringify(health), /PRIVATE/);
});

test('ordinary single-session HTTP rejects named voices without forwarding them', async t => {
  const { configs, factory, commands } = fixture();
  const session = await factory(configs.get('甲'));
  const server = await createLocalServer(session, { port: 0 });
  t.after(async () => { await server.close(); await session.close(); });
  const post = voice => fetch(server.url + '/v1/audio/speech', { method: 'POST', body: JSON.stringify({ input: 'hi', voice }) });
  assert.equal((await post('乙')).status, 400);
  assert.equal((await post('default')).status, 200);
  assert.equal(commands.length, 1);
  assert.equal(commands[0].command.voice, undefined);
});
