// MIT. Unit tests for iGPU config/doctor/env, SupervisedSession, HTTP busy policies, idle timeout, and CLI.
import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess, { spawnSync } from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { request as httpRequest } from 'node:http';
import { createServer as createNetServer } from 'node:net';
import { randomUUID } from 'node:crypto';
import { mkdtemp, mkdir, writeFile, readFile, rm, copyFile, access, realpath } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import {
  Session,
  SupervisedSession,
  createLocalServer,
  init,
  loadConfig,
  doctor,
  fingerprint,
} from '../dist/index.js';
import { validateConfig } from '../dist/config.js';

function mockSession(run, runtimeInfo = {}) {
  const child = new EventEmitter();
  child.stdin = new PassThrough();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  let ended = false;
  let killCount = 0;
  child.kill = () => {
    killCount++;
    if (!ended) {
      ended = true;
      child.stdout.end();
      child.stderr.end();
      queueMicrotask(() => child.emit('close', 1, null));
    }
    return true;
  };
  child.stdin.once('finish', () => {
    if (!ended) {
      ended = true;
      child.stdout.end();
      child.stderr.end();
      queueMicrotask(() => child.emit('close', 0, null));
    }
  });
  child.stdin.on('data', line => {
    const command = JSON.parse(line.toString());
    const send = e => child.stdout.write(JSON.stringify({ id: command.id ?? command.cancel, ...e }) + '\n');
    setImmediate(() => run({ command, send, child }));
  });
  const session = new Session(
    { source: process.cwd(), stateDir: process.cwd(), threads: 4, timeoutMs: 2000, device: 'igpu' },
    child,
  );
  session.runtimeInfo = {
    device: 'igpu',
    igpuDevice: 'AMD Radeon(TM) Graphics',
    g2pwDevice: 'cpu',
    bertDevice: 'cpu',
    accelerationRequested: 'ggml-ov',
    trtModules: [],
    ggmlModules: ['gpt-transformer-ggml-vulkan'],
    ovModules: ['sovits-encoder-ov', 'sovits-flow-decoder-ov'],
    torchModules: ['bert', 'gpt-embedding-predict-sampling'],
    ovSovitsDevice: 'cpu',
    ovSovitsPrecision: 'f32',
    rssMiB: 842.5,
    executable: 'SECRET_EXECUTABLE_PATH',
    ...runtimeInfo,
  };
  return { session, child, getKillCount: () => killCount };
}

const sendPcm = (send, data = 'AQACAAMA') => send({ event: 'pcm', sampleRate: 32000, data });

async function postJson(base, path, value, signal) {
  return fetch(base + path, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(value),
    signal,
  });
}

test('validateConfig, loadConfig, and doctor support igpu, ggml-ov, and ov-cpu', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-igpu-cfg-'));
  try {
    const cfgPath = await init(dir);
    const raw = JSON.parse(await readFile(cfgPath, 'utf8'));
    raw.device = 'igpu';
    raw.acceleration = 'ggml-ov';
    raw.ggmlGptDirectory = '.sovitskit/engines/ggml-gpt';
    raw.ggmlBinDirectory = '.sovitskit/bin/ggml';
    raw.ovSovitsDirectory = '.sovitskit/engines/ov-sovits';
    raw.ovSovitsDevice = 'cpu';
    raw.ovSovitsPrecision = 'bf16';
    raw.ovCacheDirectory = '.sovitskit/cache/openvino';
    await writeFile(cfgPath, JSON.stringify(raw, null, 2));

    const c = await loadConfig(cfgPath);
    assert.equal(c.device, 'igpu');
    assert.equal(c.acceleration, 'ggml-ov');
    assert.equal(c.ggmlGptDirectory, resolve(dir, '.sovitskit/engines/ggml-gpt'));
    assert.equal(c.ggmlBinDirectory, resolve(dir, '.sovitskit/bin/ggml'));
    assert.equal(c.ovSovitsDirectory, resolve(dir, '.sovitskit/engines/ov-sovits'));
    assert.equal(c.ovCacheDirectory, resolve(dir, '.sovitskit/cache/openvino'));
    assert.equal(c.ovSovitsDevice, 'cpu');
    assert.equal(c.ovSovitsPrecision, 'bf16');

    // iGPU forbids CUDA G2PW and CUDA BERT
    assert.throws(() => validateConfig({ ...c, g2pwDevice: 'cuda' }), /iGPU mode cannot use CUDA G2PW/);
    assert.throws(() => validateConfig({ ...c, bertDevice: 'cuda' }), /iGPU mode cannot use CUDA BERT/);

    // ggml-ov requires device=igpu and both directories
    assert.throws(() => validateConfig({ ...c, device: 'cpu' }), /ggml-ov requires device=igpu/);
    assert.throws(() => validateConfig({ ...c, device: 'cuda' }), /ggml-ov requires device=igpu/);
    assert.throws(() => validateConfig({ ...c, ggmlGptDirectory: undefined }), /ggmlGptDirectory/);
    assert.throws(() => validateConfig({ ...c, ovSovitsDirectory: undefined }), /ovSovitsDirectory/);

    // ov-cpu works on cpu or igpu, rejects cuda
    validateConfig({ ...c, device: 'cpu', acceleration: 'ov-cpu', ggmlGptDirectory: undefined });
    validateConfig({ ...c, device: 'igpu', acceleration: 'ov-cpu', ggmlGptDirectory: undefined });
    assert.throws(() => validateConfig({ ...c, device: 'cuda', acceleration: 'ov-cpu' }), /ov-cpu requires device=cpu or device=igpu/);
    assert.throws(() => validateConfig({ ...c, device: 'cpu', acceleration: 'ov-cpu', ovSovitsDirectory: undefined }), /ovSovitsDirectory/);

    // Invalid ovSovitsDevice / ovSovitsPrecision
    assert.throws(() => validateConfig({ ...c, ovSovitsDevice: 'npu' }), /ovSovitsDevice/);
    assert.throws(() => validateConfig({ ...c, ovSovitsPrecision: 'int8' }), /ovSovitsPrecision/);

    // doctor() checks ggml-gpt, ov-sovits, and ggml-bin assets
    await mkdir(c.ggmlGptDirectory, { recursive: true });
    await writeFile(resolve(c.ggmlGptDirectory, 'manifest.json'), '{}');
    await mkdir(c.ovSovitsDirectory, { recursive: true });
    await writeFile(resolve(c.ovSovitsDirectory, 'manifest.json'), '{}');
    await writeFile(resolve(c.ovSovitsDirectory, 'encoder.onnx'), 'onnx');
    await mkdir(c.ggmlBinDirectory, { recursive: true });
    await writeFile(resolve(c.ggmlBinDirectory, 'sovitskit_ggml_gpt.dll'), 'dll');

    const checks = await doctor(c);
    const byName = new Map(checks.map(x => [x.name, x.exists]));
    assert.equal(byName.get('ggml-gpt/manifest.json'), true);
    assert.equal(byName.get('ggml-gpt/weights.ggsv'), false);
    assert.equal(byName.get('ov-sovits/manifest.json'), true);
    assert.equal(byName.get('ov-sovits/encoder.onnx'), true);
    assert.equal(byName.get('ov-sovits/flow_decoder.onnx'), false);
    assert.equal(byName.get('ggml-bin/sovitskit_ggml_gpt.dll'), true);
    assert.equal(byName.get('ggml-bin/ggml-vulkan.dll'), false);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('iGPU Session launch isolates CUDA, disables implicit Vulkan layers, and passes SOVITSKIT_GGML_BIN_DIR', () => {
  const oldSpawn = childProcess.spawn;
  let captured;
  const child = new EventEmitter();
  child.stdin = new PassThrough();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  childProcess.spawn = (_exe, _args, options) => {
    captured = options.env;
    return child;
  };
  syncBuiltinESMExports();
  try {
    const binDir = resolve('bin/ggml-vulkan');
    new Session({
      device: 'igpu',
      ggmlBinDirectory: binDir,
      stateDir: resolve('state'),
      source: process.cwd(),
      python: 'unused',
      threads: 4,
    });
    assert.equal(captured.CUDA_VISIBLE_DEVICES, '');
    assert.equal(captured.VK_LOADER_LAYERS_DISABLE, '~implicit~');
    assert.equal(captured.SOVITSKIT_GGML_BIN_DIR, binDir);
    assert.equal(captured.CUDA_CACHE_PATH, undefined);
    assert.equal(captured.PYTORCH_CUDA_ALLOC_CONF, undefined);
  } finally {
    childProcess.spawn = oldSpawn;
    syncBuiltinESMExports();
    child.stdout.end();
    child.stderr.end();
    child.stdin.end();
    child.emit('close', 0, null);
  }
});

test('Session forwards iGPU/OpenVINO/RSS telemetry into Metrics and runtimeInfo', async () => {
  const { session } = mockSession(({ send }) => {
    sendPcm(send);
    send({
      event: 'done',
      accelerationRequested: 'ggml-ov',
      accelerationUsed: 'ggml-ov',
      igpuDevice: 'AMD Radeon(TM) Graphics',
      ggmlModules: ['gpt-transformer-ggml-vulkan'],
      ovModules: ['sovits-encoder-ov', 'sovits-flow-decoder-ov'],
      ovSovitsDevice: 'cpu',
      ovSovitsPrecision: 'f32',
      rssMiB: 912.25,
    });
  });
  try {
    const stream = session.synthesizeStream({ text: 'hello' });
    for await (const _chunk of stream) { /* drain */ }
    const m = await stream.completed;
    assert.equal(m.igpuDevice, 'AMD Radeon(TM) Graphics');
    assert.deepEqual(m.ggmlModules, ['gpt-transformer-ggml-vulkan']);
    assert.deepEqual(m.ovModules, ['sovits-encoder-ov', 'sovits-flow-decoder-ov']);
    assert.equal(m.ovSovitsDevice, 'cpu');
    assert.equal(m.ovSovitsPrecision, 'f32');
    assert.equal(m.rssMiB, 912.25);
    assert.equal(session.runtimeInfo.rssMiB, 912.25);
  } finally {
    await session.close();
  }
});

test('SupervisedSession runs startup warmup and auto-recovers after worker crash with sanitized telemetry', async () => {
  const events = [];
  const warmups = [];
  const sessions = [];
  let spawnCount = 0;

  const factory = async () => {
    spawnCount++;
    const idx = spawnCount;
    const m = mockSession(({ command, send }) => {
      if (command.cancel) {
        send({ event: 'cancelled' });
        return;
      }
      if (command.text === 'warmup-probe') {
        warmups.push(idx);
      }
      sendPcm(send, idx === 1 ? 'AAA=' : 'AQACAAMA');
      send({ event: 'done', accelerationUsed: 'ggml-ov', rssMiB: 750 + idx });
    });
    sessions.push(m);
    return m.session;
  };

  const sup = await SupervisedSession.start(
    { reference: { text: 'ref', language: 'zh' } },
    {
      warmupOnStart: true,
      warmupText: 'warmup-probe',
      backoffMs: [15, 30],
      sessionFactory: factory,
      onEvent: ev => events.push(ev.type),
    },
  );

  try {
    assert.equal(sup.status, 'ready');
    assert.deepEqual(warmups, [1]);
    assert.deepEqual(events.slice(0, 3), ['starting', 'warming', 'ready']);
    assert.equal(sup.healthInfo().completedRequests, 0);
    assert.equal(sup.healthInfo().restartCount, 0);

    // Real user request increments completedRequests
    const s1 = sup.synthesizeStream({ text: 'real-1' });
    for await (const _ of s1) { /* drain */ }
    await s1.completed;
    assert.equal(sup.healthInfo().completedRequests, 1);

    // Crash the underlying worker while idle (injecting a raw private path error!)
    sessions[0].child.stdout.write(JSON.stringify({ event: 'error', message: 'Fatal at C:\\Private\\secret\\worker.py line 99' }) + '\n');
    await new Promise(r => setImmediate(r));
    assert.ok(['recovering', 'warming', 'ready'].includes(sup.status));

    // Wait for automatic recovery + second warmup to complete
    await sup.whenReady(2000);
    assert.equal(sup.status, 'ready');
    assert.equal(spawnCount, 2);
    assert.deepEqual(warmups, [1, 2]);
    const health = sup.healthInfo();
    assert.equal(health.restartCount, 1);
    assert.equal(health.lastRestartReason, 'Worker fault');
    assert.equal(JSON.stringify(health).includes('Private'), false);

    // Follow-up synthesis works on the recovered worker
    const s2 = sup.synthesizeStream({ text: 'real-2' });
    const bufs = [];
    for await (const c of s2) bufs.push(c.pcm);
    await s2.completed;
    assert.equal(Buffer.concat(bufs).toString('base64'), 'AQACAAMA');
    assert.equal(sup.healthInfo().completedRequests, 2);
  } finally {
    await sup.close();
    assert.equal(sup.status, 'closed');
  }
});

test('HTTP server idleTimeoutMs permits long multi-chunk streams and aborts stalled streams', async () => {
  // 1) Long multi-chunk stream: 6 chunks spaced 45ms apart = 270ms total > idleTimeoutMs(150ms), MUST succeed!
  const { session: longSession } = mockSession(({ command, send }) => {
    if (command.cancel) { send({ event: 'cancelled' }); return; }
    let n = 0;
    const iv = setInterval(() => {
      n++;
      sendPcm(send);
      if (n >= 6) {
        clearInterval(iv);
        send({ event: 'done' });
      }
    }, 45);
  });
  const longServer = await createLocalServer(longSession, { port: 0, idleTimeoutMs: 150 });
  try {
    assert.equal(longServer.server.requestTimeout, 0);
    const res = await postJson(longServer.url, '/v1/audio/speech', { input: 'long multi-sentence stream' });
    assert.equal(res.status, 200);
    const buf = Buffer.from(await res.arrayBuffer());
    assert.equal(buf.length, 6 * 6);
  } finally {
    await longServer.close();
    await longSession.close();
  }

  // 2) Stalled first-chunk stream: worker never emits PCM -> 504 after idleTimeoutMs, then next request succeeds!
  let reqNum = 0;
  const { session: stallSession } = mockSession(({ command, send }) => {
    if (command.cancel) { send({ event: 'cancelled' }); return; }
    reqNum++;
    if (reqNum === 1) return; // stall forever
    sendPcm(send);
    send({ event: 'done' });
  });
  const stallServer = await createLocalServer(stallSession, { port: 0, idleTimeoutMs: 120 });
  try {
    const stalled = await postJson(stallServer.url, '/v1/audio/speech', { input: 'stall-me', request_id: 'stall-1' });
    assert.equal(stalled.status, 504);
    const body = await stalled.json();
    assert.equal(body.request_id, 'stall-1');
    // Session recovers cleanly for next request
    const ok = await postJson(stallServer.url, '/v1/audio/speech', { input: 'after-stall' });
    assert.equal(ok.status, 200);
    assert.equal((await ok.arrayBuffer()).byteLength, 6);
  } finally {
    await stallServer.close();
    await stallSession.close();
  }
});

test('HTTP busyPolicy=queue serves FIFO, returns 429 when full, and drops disconnected waiters immediately', async () => {
  const seenTexts = [];
  let releaseFirst;
  const firstStarted = new Promise(r => { releaseFirst = r; });
  let finishFirst;
  const { session } = mockSession(({ command, send }) => {
    if (command.cancel) { send({ event: 'cancelled' }); return; }
    seenTexts.push(command.text);
    const payload = Buffer.from(command.text.padEnd(2, ' ').slice(0, 2), 'utf8').toString('base64');
    if (command.text === 'R1') {
      sendPcm(send, payload);
      finishFirst = () => send({ event: 'done' });
      releaseFirst();
    } else {
      sendPcm(send, payload);
      send({ event: 'done' });
    }
  });

  const service = await createLocalServer(session, { port: 0, busyPolicy: 'queue', queueCapacity: 2 });
  try {
    const p1 = postJson(service.url, '/v1/audio/speech', { input: 'R1', request_id: 'r1' });
    await firstStarted;

    // Enqueue R2 (will disconnect while queued) and R3 (stays queued)
    const ac2 = new AbortController();
    const p2 = postJson(service.url, '/v1/audio/speech', { input: 'R2', request_id: 'r2' }, ac2.signal).catch(e => e);
    // Wait until R2 is queued
    for (let i = 0; i < 40; i++) {
      const h = await (await fetch(service.url + '/health')).json();
      if (h.queueDepth === 1) break;
      await new Promise(r => setTimeout(r, 5));
    }
    const p3 = postJson(service.url, '/v1/audio/speech', { input: 'R3', request_id: 'r3' });
    for (let i = 0; i < 40; i++) {
      const h = await (await fetch(service.url + '/health')).json();
      if (h.queueDepth === 2) break;
      await new Promise(r => setTimeout(r, 5));
    }

    // Queue is now full (2/2) -> R4 must get 429!
    const r4 = await postJson(service.url, '/v1/audio/speech', { input: 'R4', request_id: 'r4' });
    assert.equal(r4.status, 429);

    // Disconnect R2 while still queued -> queueDepth immediately drops to 1 and R2 never reaches worker!
    ac2.abort();
    await p2;
    for (let i = 0; i < 40; i++) {
      const h = await (await fetch(service.url + '/health')).json();
      if (h.queueDepth === 1) break;
      await new Promise(r => setTimeout(r, 5));
    }
    assert.equal((await (await fetch(service.url + '/health')).json()).queueDepth, 1);

    // Enqueue R5 now that there's room again
    const p5 = postJson(service.url, '/v1/audio/speech', { input: 'R5', request_id: 'r5' });
    for (let i = 0; i < 40; i++) {
      const h = await (await fetch(service.url + '/health')).json();
      if (h.queueDepth === 2) break;
      await new Promise(r => setTimeout(r, 5));
    }

    // Finish R1 -> R3 then R5 execute in strict FIFO order; R2 never executes!
    finishFirst();
    const [res1, res3, res5] = await Promise.all([p1, p3, p5]);
    assert.equal(res1.status, 200);
    assert.equal(res3.status, 200);
    assert.equal(res5.status, 200);
    assert.equal(Buffer.from(await res1.arrayBuffer()).toString('utf8'), 'R1');
    assert.equal(Buffer.from(await res3.arrayBuffer()).toString('utf8'), 'R3');
    assert.equal(Buffer.from(await res5.arrayBuffer()).toString('utf8'), 'R5');
    assert.deepEqual(seenTexts, ['R1', 'R3', 'R5']);
  } finally {
    await service.close();
    await session.close();
  }
});

test('HTTP busyPolicy=preempt cancels active synthesis cleanly and starts incoming request immediately', async () => {
  let cancels = 0;
  let firstChunkSent;
  const firstActive = new Promise(r => { firstChunkSent = r; });
  const { session } = mockSession(({ command, send }) => {
    if (command.cancel) {
      cancels++;
      send({ event: 'cancelled' });
      return;
    }
    if (command.text === 'slow-first') {
      sendPcm(send, 'AAA=');
      firstChunkSent();
      // Never sends done unless cancelled
      return;
    }
    sendPcm(send, 'AQACAAMA');
    send({ event: 'done' });
  });

  const service = await createLocalServer(session, { port: 0, busyPolicy: 'preempt' });
  try {
    const first = await postJson(service.url, '/v1/audio/speech', { input: 'slow-first', request_id: 'old' });
    assert.equal(first.status, 200);
    const reader = first.body.getReader();
    await firstActive;
    const chunk1 = await reader.read();
    assert.equal(chunk1.value.length, 2);

    const invalid = await postJson(service.url, '/v1/audio/speech', { input: 'bad', emotion: 'unbound' });
    assert.equal(invalid.status, 400);
    assert.equal(cancels, 0);

    // Incoming preempting request immediately cancels slow-first and returns its own PCM!
    const second = await postJson(service.url, '/v1/audio/speech', { input: 'urgent-second', request_id: 'new' });
    assert.equal(second.status, 200);
    assert.equal(second.headers.get('x-request-id'), 'new');
    assert.equal(Buffer.from(await second.arrayBuffer()).toString('base64'), 'AQACAAMA');
    assert.equal(cancels, 1);
    await reader.read().catch(() => {});
  } finally {
    await service.close();
    await session.close();
  }
});

test('HTTP playback feedback follows one live stream even when clients reuse request IDs', async () => {
  const reports = [];
  let finish;
  const { session } = mockSession(({ command, send }) => {
    if (command.playback !== undefined) {
      if (command.bufferedMs === 123.5 || command.bufferedMs === 0) reports.push(command.bufferedMs);
      return;
    }
    if (command.cancel) return send({ event: 'cancelled' });
    finish = () => send({ event: 'done' });
    sendPcm(send, Buffer.alloc(32000).toString('base64'));
  }, { dynamicScheduling: true });
  const service = await createLocalServer(session, { port: 0, busyPolicy: 'preempt' });
  const start = () => postJson(service.url, '/v1/audio/speech', { input: 'test', request_id: 'reused' });
  const report = (playback_id, buffered_ms) => postJson(service.url, '/v1/audio/playback', { playback_id, buffered_ms });
  try {
    const first = await start();
    const old = first.headers.get('x-sovitskit-playback-id');
    assert.ok(old);
    const drained = first.arrayBuffer().catch(() => {});
    const second = await start();
    const token = second.headers.get('x-sovitskit-playback-id');
    assert.notEqual(token, old);
    assert.equal((await report(old, 123.5)).status, 409);
    assert.equal((await report(token, -1)).status, 400);
    assert.equal((await report(token, 123.5)).status, 204);
    assert.equal((await report(token, 0)).status, 204);
    finish();
    await Promise.all([drained, second.arrayBuffer()]);
    assert.deepEqual(reports, [123.5, 0]);
    assert.equal((await report(token, 0)).status, 409);
    const health = await (await fetch(service.url + '/health')).json();
    assert.equal(health.backend.lastPlayback.reports, 2);
    assert.equal(JSON.stringify(health).includes(token), false);
  } finally {
    await service.close();
    await session.close();
  }
});

test('HTTP /health exposes enriched supervisor & backend telemetry without leaking private paths', async () => {
  let resolveSpawn;
  const spawnGate = new Promise(r => { resolveSpawn = r; });
  const { session } = mockSession(({ command, send }) => {
    if (command.cancel) { send({ event: 'cancelled' }); return; }
    sendPcm(send);
    send({ event: 'done', accelerationUsed: 'ggml-ov', rssMiB: 799.5 });
  }, { fixedChunkFrames: 18, autoTune: { mode: 'eco', status: 'cached', elapsedMs: 3.5, path: 'SECRET_TUNING_PATH' } });

  const sup = SupervisedSession.create(
    { reference: { text: 'warm', language: 'zh' } },
    {
      warmupOnStart: true,
      sessionFactory: async () => {
        await spawnGate;
        return session;
      },
    },
  );
  const service = await createLocalServer(sup, { port: 0, busyPolicy: 'preempt' });
  try {
    // While starting, /health returns 503 with status='starting'
    const startingRes = await fetch(service.url + '/health');
    assert.equal(startingRes.status, 503);
    const startingBody = await startingRes.json();
    assert.equal(startingBody.status, 'starting');
    assert.equal(startingBody.busyPolicy, 'preempt');

    // Unblock spawn -> warmup -> ready
    resolveSpawn();
    await sup.whenReady(2000);

    const readyRes = await fetch(service.url + '/health');
    assert.equal(readyRes.status, 200);
    const health = await readyRes.json();
    assert.equal(health.status, 'ready');
    assert.equal(health.busy, false);
    assert.equal(health.busyPolicy, 'preempt');
    assert.equal(health.queueDepth, 0);
    assert.equal(health.queueCapacity, 0);
    assert.equal(typeof health.uptimeSeconds, 'number');
    assert.equal(health.restartCount, 0);
    assert.equal(health.backend.device, 'igpu');
    assert.equal(health.backend.igpuDevice, 'AMD Radeon(TM) Graphics');
    assert.deepEqual(health.backend.ggmlModules, ['gpt-transformer-ggml-vulkan']);
    assert.deepEqual(health.backend.ovModules, ['sovits-encoder-ov', 'sovits-flow-decoder-ov']);
    assert.equal(health.backend.ovSovitsDevice, 'cpu');
    assert.equal(health.backend.ovSovitsPrecision, 'f32');
    assert.equal(health.backend.rssMiB, 799.5);
    assert.equal(health.backend.fixedChunkFrames, 18);
    assert.deepEqual(health.backend.autoTune, { mode: 'eco', status: 'cached', elapsedMs: 3.5 });
    assert.equal(JSON.stringify(health).includes('SECRET_EXECUTABLE_PATH'), false);
  } finally {
    await service.close();
    await sup.close();
  }
});

test('CLI supports prepare-ggml-gpt/prepare-ov-sovits on cpu/igpu and validates new serve/serve-stop options', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-cli-igpu-'));
  try {
    const cfgPath = await init(dir);
    const raw = JSON.parse(await readFile(cfgPath, 'utf8'));
    raw.device = 'igpu';
    raw.acceleration = 'ggml-ov';
    raw.ggmlGptDirectory = '.sovitskit/engines/ggml-gpt';
    raw.ovSovitsDirectory = '.sovitskit/engines/ov-sovits';
    raw.ggmlBinDirectory = '.sovitskit/bin/ggml';
    await writeFile(cfgPath, JSON.stringify(raw, null, 2));

    // prepare-ggml-gpt and prepare-ov-sovits work on igpu without requiring CUDA and check base runtime assets (not unbuilt outputs)
    for (const cmd of ['prepare-ggml-gpt', 'prepare-ov-sovits']) {
      const res = spawnSync(process.execPath, [resolve('dist/cli.js'), cmd, '--out', resolve(dir, 'out-dir'), '--config', cfgPath], {
        cwd: dir,
        encoding: 'utf8',
        windowsHide: true,
      });
      assert.equal(res.status, 1);
      assert.match(res.stderr, /Missing runtime assets/);
      assert.doesNotMatch(res.stderr, /requires device=cuda/);
      assert.doesNotMatch(res.stderr, /weights\.ggsv|flow_decoder\.onnx|ggml-vulkan\.dll/);
    }

    // serve rejects bad busy-policy, queue-capacity, and idle-timeout-ms before loading models
    for (const args of [
      ['--busy-policy', 'bogus'],
      ['--busy-policy', 'reject', '--queue-capacity', '2'],
      ['--idle-timeout-ms', '10'],
    ]) {
      const res = spawnSync(process.execPath, [resolve('dist/cli.js'), 'serve', '--config', cfgPath, ...args], {
        cwd: dir,
        encoding: 'utf8',
        windowsHide: true,
      });
      assert.equal(res.status, 1);
      assert.doesNotMatch(res.stderr, /Missing runtime assets/);
    }

    // serve-stop requires --control-file
    const stopNoArg = spawnSync(process.execPath, [resolve('dist/cli.js'), 'serve-stop'], {
      cwd: dir,
      encoding: 'utf8',
      windowsHide: true,
    });
    assert.equal(stopNoArg.status, 1);
    assert.match(stopNoArg.stderr, /--control-file/);

    // doctor prints igpu device and cpu default bertDevice
    const docRes = spawnSync(process.execPath, [resolve('dist/cli.js'), 'doctor', '--config', cfgPath], {
      cwd: dir,
      encoding: 'utf8',
      windowsHide: true,
    });
    const docJson = JSON.parse(docRes.stdout);
    assert.equal(docJson.device, 'igpu');
    assert.equal(docJson.bertDevice, 'cpu');
    assert.equal(docJson.acceleration, 'ggml-ov');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('SupervisedSession recovers from mid-request crash and cancels backoff immediately on close()', async () => {
  let attempt = 0;
  const sup = await SupervisedSession.start(
    { reference: { text: 'ref', language: 'zh' } },
    {
      backoffMs: [20, 5000],
      sessionFactory: async () => {
        attempt++;
        const idx = attempt;
        if (idx === 3) throw new Error('Simulated startup failure');
        const m = mockSession(({ command, send, child }) => {
          if (command.cancel) { send({ event: 'cancelled' }); return; }
          if (idx === 1 && command.text === 'crash-mid') {
            sendPcm(send);
            child.kill();
            return;
          }
          sendPcm(send, 'AQACAAMA');
          send({ event: 'done' });
        });
        return m.session;
      },
    },
  );
  try {
    // Mid-request crash rejects stream, increments failedRequests, and auto-recovers
    const s = sup.synthesizeStream({ text: 'crash-mid' });
    await s.next();
    await assert.rejects(s.completed, /Runtime exited/);
    await sup.whenReady(2000);
    const h = sup.healthInfo();
    assert.equal(h.failedRequests, 1);
    assert.equal(h.restartCount, 1);
    assert.equal(h.lastRestartReason, 'Worker exited unexpectedly');

    // Recovery session serves follow-up request
    const s2 = sup.synthesizeStream({ text: 'ok' });
    for await (const _ of s2) { /* drain */ }
    await s2.completed;
    assert.equal(sup.healthInfo().completedRequests, 1);

    // Trigger recovery into a long 5000ms backoff after failure, then verify close() aborts backoff immediately
    sup.triggerRecovery(new Error('Forced restart'));
    await new Promise(r => setTimeout(r, 60));
    const t0 = Date.now();
    await sup.close();
    assert.ok(Date.now() - t0 < 1000, 'close() must abort backoff sleep immediately');
    assert.equal(sup.status, 'closed');
  } finally {
    await sup.close();
  }
});

test('CLI serve-stop sends token-authenticated stop over named pipe and rejects stale pipes', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-ctrl-'));
  const pipe = `\\\\.\\pipe\\sovitskit-test-${randomUUID().replaceAll('-', '').slice(0, 16)}`;
  const token = 'test-secret-token-12345';
  const controlPath = resolve(dir, 'service.control.json');
  let receivedStop = false;

  const pipeServer = createNetServer(socket => {
    let data = '';
    socket.on('data', chunk => {
      data += chunk.toString('utf8');
      if (!data.includes('\n')) return;
      const msg = JSON.parse(data);
      if (msg.command === 'stop' && msg.token === token) {
        receivedStop = true;
        socket.end('stopped\n');
      } else {
        socket.destroy();
      }
    });
  });

  try {
    await new Promise((res, rej) => { pipeServer.once('error', rej); pipeServer.listen(pipe, res); });
    await writeFile(controlPath, JSON.stringify({ pid: process.pid, pipe, token, state: 'ready' }));

    const ok = await new Promise((res, rej) => {
      childProcess.execFile(
        process.execPath,
        [resolve('dist/cli.js'), 'serve-stop', '--control-file', controlPath],
        { cwd: dir, windowsHide: true },
        (err, stdout, stderr) => (err ? rej(new Error(stderr || err.message)) : res(stdout)),
      );
    });
    assert.equal(receivedStop, true);
    assert.equal(JSON.parse(ok).stopped, true);

    await new Promise(res => pipeServer.close(res));

    // After pipe closes, serve-stop fails cleanly without killing any PID
    const stale = spawnSync(
      process.execPath,
      [resolve('dist/cli.js'), 'serve-stop', '--control-file', controlPath],
      { cwd: dir, encoding: 'utf8', windowsHide: true },
    );
    assert.equal(stale.status, 1);
    assert.match(stale.stderr, /No running service responded/);
  } finally {
    try { pipeServer.close(); } catch { /* ignore */ }
    await rm(dir, { recursive: true, force: true });
  }
});

test('ggml-ov-native config validation, lean doctor() (dir & file referenceNativePath), and provenance fingerprint', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-native-cfg-'));
  try {
    const stateDir = resolve(dir, '.sovitskit');
    const pythonPath = resolve(stateDir, 'runtimes/py311-igpu-native/python.exe');
    const gptDir = resolve(stateDir, 'native/ggml-gpt');
    const sovitsDir = resolve(stateDir, 'native/ov-sovits');
    const frontendDir = resolve(stateDir, 'native/ov-frontend');
    const refDir = resolve(stateDir, 'native/reference');
    const binDir = resolve(stateDir, 'native/bin');
    await Promise.all([
      mkdir(resolve(stateDir, 'runtimes/py311-igpu-native'), { recursive: true }),
      mkdir(gptDir, { recursive: true }),
      mkdir(sovitsDir, { recursive: true }),
      mkdir(frontendDir, { recursive: true }),
      mkdir(refDir, { recursive: true }),
      mkdir(binDir, { recursive: true }),
    ]);

    const cfgPath = resolve(dir, 'native.local.json');
    // Lean config: intentionally omits source, models, and reference!
    const raw = {
      schemaVersion: 1,
      backend: 'python',
      device: 'igpu',
      acceleration: 'ggml-ov-native',
      python: '.sovitskit/runtimes/py311-igpu-native/python.exe',
      stateDir: '.sovitskit',
      ggmlGptDirectory: '.sovitskit/native/ggml-gpt',
      ggmlBinDirectory: '.sovitskit/native/bin',
      ovSovitsDirectory: '.sovitskit/native/ov-sovits',
      ovSovitsDevice: 'cpu',
      ovSovitsPrecision: 'bf16',
      ovFrontendDirectory: '.sovitskit/native/ov-frontend',
      ovBertPrecision: 'bf16',
      referenceNativePath: '.sovitskit/native/reference',
      pipelineOverlap: true,
      threads: 4,
      timeoutMs: 60000,
    };
    await writeFile(cfgPath, JSON.stringify(raw, null, 2));

    const c = await loadConfig(cfgPath);
    assert.equal(c.acceleration, 'ggml-ov-native');
    assert.equal(c.ovFrontendDirectory, frontendDir);
    assert.equal(c.referenceNativePath, refDir);
    assert.equal(c.ovBertPrecision, 'bf16');
    assert.equal(c.pipelineOverlap, true);
    assert.equal(c.source, undefined);
    assert.equal(c.models, undefined);

    // Validation rejections for ggml-ov-native
    assert.throws(() => validateConfig({ ...c, device: 'cpu' }), /ggml-ov-native requires device=igpu/);
    assert.throws(() => validateConfig({ ...c, device: 'cuda' }), /ggml-ov-native requires device=igpu/);
    assert.throws(() => validateConfig({ ...c, ovFrontendDirectory: undefined }), /ovFrontendDirectory/);
    assert.throws(() => validateConfig({ ...c, referenceNativePath: undefined }), /referenceNativePath/);
    assert.throws(() => validateConfig({ ...c, ggmlGptDirectory: undefined }), /ggmlGptDirectory/);
    assert.throws(() => validateConfig({ ...c, ovSovitsDirectory: undefined }), /ovSovitsDirectory/);
    assert.throws(() => validateConfig({ ...c, ovBertPrecision: 'int4' }), /ovBertPrecision/);
    assert.throws(() => validateConfig({ ...c, pipelineOverlap: 'yes' }), /pipelineOverlap/);
    for (const prec of ['f32', 'bf16', 'f16']) {
      validateConfig({ ...c, ovBertPrecision: prec });
    }
    // Round 4: ovThreads and gptPrefillDevice validation
    validateConfig({ ...c, ovThreads: 8, gptPrefillDevice: 'igpu' });
    validateConfig({ ...c, ovThreads: 8, gptPrefillDevice: 'cpu' });
    for (const autoTune of [false, 'eco', 'balanced', 'latency']) validateConfig({ ...c, autoTune });
    validateConfig({ ...c, autoTune: false, dynamicScheduling: true });
    assert.throws(() => validateConfig({ ...c, dynamicScheduling: 'true' }), /dynamicScheduling/);
    assert.throws(() => validateConfig({ ...c, dynamicScheduling: true, ggmlDevice: 'cpu' }), /iGPU/);
    assert.throws(() => validateConfig({ ...c, autoTune: 'cuda' }), /autoTune/);
    assert.throws(() => validateConfig({ ...c, autoTune: 'eco', ggmlDevice: 'cpu' }), /iGPU/);
    assert.throws(() => validateConfig({ ...c, ovThreads: 0 }), /ovThreads/);
    assert.throws(() => validateConfig({ ...c, ovThreads: 65 }), /ovThreads/);
    assert.throws(() => validateConfig({ ...c, ovThreads: 4.5 }), /ovThreads/);
    assert.throws(() => validateConfig({ ...c, gptPrefillDevice: 'cuda' }), /gptPrefillDevice/);
    assert.throws(() => validateConfig({ ...c, acceleration: 'ggml-ov', source: resolve(stateDir, 'runtimes/src'), models: { gpt: resolve(dir, 'a'), sovits: resolve(dir, 'b'), bert: resolve(dir, 'c'), hubert: resolve(dir, 'd') }, reference: { audio: resolve(dir, 'r.wav'), text: 'hi', language: 'zh' }, gptPrefillDevice: 'cpu' }), /requires acceleration=ggml-ov-native/);

    // Create all native runtime files (zero raw .ckpt/.pth/BERT/HuBERT/source!)
    await writeFile(pythonPath, 'fake-python');
    for (const f of ['manifest.json', 'weights.ggsv', 'gpt_aux.npz']) await writeFile(resolve(gptDir, f), '{}');
    for (const f of ['manifest.json', 'encoder.onnx', 'flow_decoder.onnx', 'sovits_aux.npz']) await writeFile(resolve(sovitsDir, f), '{}');
    for (const f of ['manifest.json', 'bert_22l.xml', 'bert_22l.bin', 'vocab.txt', 'g2pw.xml', 'g2pw.bin']) await writeFile(resolve(frontendDir, f), '{}');
    for (const f of ['manifest.json', 'reference_native.npz']) await writeFile(resolve(refDir, f), '{}');
    for (const f of ['sovitskit_ggml_gpt.dll', 'ggml-vulkan.dll']) await writeFile(resolve(binDir, f), 'dll');

    const dirChecks = await doctor(c);
    assert.ok(dirChecks.every(x => x.exists), `Missing native checks: ${JSON.stringify(dirChecks.filter(x => !x.exists))}`);
    const checkNames = new Set(dirChecks.map(x => x.name));
    assert.ok(checkNames.has('ggml-gpt/gpt_aux.npz'));
    assert.equal(checkNames.has('ggml-gpt/prefill.onnx'), false);
    assert.ok(checkNames.has('ov-sovits/sovits_aux.npz'));
    assert.ok(checkNames.has('ov-frontend/bert_22l.xml'));
    assert.ok(checkNames.has('ov-frontend/g2pw.xml'));
    assert.ok(checkNames.has('reference-native/reference_native.npz'));
    assert.ok(checkNames.has('reference-native/manifest.json'));
    assert.equal(checkNames.has('source'), false);
    assert.equal(checkNames.has('gpt'), false);

    // A pinned CPU prefill needs an ONNX file in v1. Auto tuning can use the iGPU alone.
    const manual = { ...c, gptPrefillDevice: 'cpu', autoTune: false };
    assert.ok((await doctor({ ...c, gptPrefillDevice: 'cpu' })).every(x => x.exists));
    const cpuPrefillChecksMissing = await doctor(manual);
    assert.equal(cpuPrefillChecksMissing.find(x => x.name === 'ggml-gpt/prefill.onnx')?.exists, false);
    await writeFile(resolve(gptDir, 'manifest.json'), '{"formatVersion":2}');
    const sharedWeightsChecks = await doctor(manual);
    assert.ok(sharedWeightsChecks.every(x => x.exists));
    await writeFile(resolve(gptDir, 'manifest.json'), '{"formatVersion":1}');
    await writeFile(resolve(gptDir, 'prefill.onnx'), 'onnx');
    const cpuPrefillChecksPresent = await doctor(manual);
    assert.equal(cpuPrefillChecksPresent.find(x => x.name === 'ggml-gpt/prefill.onnx')?.exists, true);

    await writeFile(resolve(sovitsDir, 'manifest.json'), '{"sourceMode":"polyphase-ir"}');
    for (const name of ['encoder.xml', 'encoder.bin', 'flow_decoder.xml']) {
      await writeFile(resolve(sovitsDir, name), 'ir');
    }
    const incompleteIr = await doctor(c);
    assert.deepEqual(incompleteIr.filter(x => !x.exists).map(x => x.name), ['ov-sovits/flow_decoder.bin']);
    assert.ok(!incompleteIr.some(x => x.name.endsWith('.onnx')));
    await writeFile(resolve(sovitsDir, 'flow_decoder.bin'), 'weights');

    // Direct .npz file path for referenceNativePath also works
    const directRefCfg = { ...c, referenceNativePath: resolve(refDir, 'reference_native.npz') };
    const fileChecks = await doctor(directRefCfg);
    assert.ok(fileChecks.every(x => x.exists));
    assert.ok(fileChecks.some(x => x.name === 'reference-native' && x.exists));

    // Provenance fingerprint works on lean ggml-ov-native config without source/models
    const fp = await fingerprint(c);
    assert.deepEqual(
      fp.files.map(f => f.name).sort(),
      ['ggmlGptManifest', 'ovFrontendManifest', 'ovSovitsManifest', 'referenceNativeManifest'],
    );

    // CLI doctor exits 0 on complete lean ggml-ov-native config and emits ovBertPrecision + pipelineOverlap
    const docCli = spawnSync(process.execPath, [resolve('dist/cli.js'), 'doctor', '--config', cfgPath], {
      cwd: dir,
      encoding: 'utf8',
      windowsHide: true,
    });
    assert.equal(docCli.status, 0, docCli.stderr);
    const docJson = JSON.parse(docCli.stdout);
    assert.equal(docJson.acceleration, 'ggml-ov-native');
    assert.equal(docJson.ovBertPrecision, 'bf16');
    assert.equal(docJson.pipelineOverlap, true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('Session routes ggml-ov-native to worker_igpu_native.py and forwards zeroTorch telemetry to Metrics and /health', async () => {
  const oldSpawn = childProcess.spawn;
  const calls = [];
  const makeDummyChild = () => {
    const ch = new EventEmitter();
    ch.stdin = new PassThrough();
    ch.stdout = new PassThrough();
    ch.stderr = new PassThrough();
    return ch;
  };
  const spawnedChildren = [];
  childProcess.spawn = (exe, args, options) => {
    calls.push({ exe, args, cwd: options.cwd, env: options.env });
    const ch = makeDummyChild();
    spawnedChildren.push(ch);
    return ch;
  };
  syncBuiltinESMExports();
  try {
    const stateDir = resolve('state-native-test');
    const binDir = resolve('bin-native-test');
    new Session({
      device: 'igpu',
      acceleration: 'ggml-ov-native',
      ggmlBinDirectory: binDir,
      stateDir,
      python: 'py-native',
      threads: 4,
    });
    new Session({
      device: 'igpu',
      acceleration: 'ggml-ov',
      stateDir,
      source: process.cwd(),
      python: 'py-legacy',
      threads: 4,
    });
    assert.equal(calls.length, 2);
    assert.match(calls[0].args[2], /worker_igpu_native\.py$/);
    assert.equal(calls[0].cwd, stateDir);
    assert.equal(calls[0].env.CUDA_VISIBLE_DEVICES, '');
    assert.equal(calls[0].env.VK_LOADER_LAYERS_DISABLE, '~implicit~');
    assert.equal(calls[0].env.SOVITSKIT_GGML_BIN_DIR, binDir);
    assert.match(calls[1].args[2], /worker\.py$/);
  } finally {
    childProcess.spawn = oldSpawn;
    syncBuiltinESMExports();
    for (const ch of spawnedChildren) {
      ch.stdout.end();
      ch.stderr.end();
      ch.stdin.end();
      ch.emit('close', 0, null);
    }
  }

  // Verify zeroTorch, ovBertPrecision, pipelineOverlap in Metrics and GET /health
  const { session } = mockSession(
    ({ send }) => {
      sendPcm(send);
      send({
        event: 'done',
        accelerationRequested: 'ggml-ov-native',
        accelerationUsed: 'ggml-ov-native',
        zeroTorch: true,
        ovBertPrecision: 'bf16',
        ovThreads: 8,
        gptPrefillDevice: 'cpu',
        pipelineOverlap: true,
        rssMiB: 685.4,
      });
    },
    {
      accelerationRequested: 'ggml-ov-native',
      zeroTorch: true,
      ovBertPrecision: 'bf16',
      ovThreads: 8,
      gptPrefillDevice: 'cpu',
      pipelineOverlap: true,
      ovModules: ['g2pw-ov', 'bert-22l-ov', 'sovits-encoder-ov', 'sovits-flow-decoder-ov'],
      torchModules: [],
      rssMiB: 640.0,
    },
  );
  const service = await createLocalServer(session, { port: 0, busyPolicy: 'preempt' });
  try {
    const s = session.synthesizeStream({ text: 'native zero torch' });
    for await (const _ of s) { /* drain */ }
    const m = await s.completed;
    assert.equal(m.zeroTorch, true);
    assert.equal(m.ovBertPrecision, 'bf16');
    assert.equal(m.ovThreads, 8);
    assert.equal(m.gptPrefillDevice, 'cpu');
    assert.equal(m.pipelineOverlap, true);
    assert.equal(m.rssMiB, 685.4);

    const health = await (await fetch(service.url + '/health')).json();
    assert.equal(health.backend.zeroTorch, true);
    assert.equal(health.backend.ovBertPrecision, 'bf16');
    assert.equal(health.backend.ovThreads, 8);
    assert.equal(health.backend.gptPrefillDevice, 'cpu');
    assert.equal(health.backend.pipelineOverlap, true);
    assert.equal(health.backend.rssMiB, 685.4);
    assert.equal(JSON.stringify(health).includes('SECRET_EXECUTABLE_PATH'), false);
  } finally {
    await service.close();
    await session.close();
  }
});

test('CLI supports prepare-ov-frontend and prepare-igpu-native option parsing and asset checks on cpu/igpu', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-cli-native-'));
  try {
    const cfgPath = await init(dir);
    const raw = JSON.parse(await readFile(cfgPath, 'utf8'));
    raw.device = 'igpu';
    await writeFile(cfgPath, JSON.stringify(raw, null, 2));

    for (const cmd of ['prepare-ov-frontend', 'prepare-igpu-native']) {
      const noOut = spawnSync(process.execPath, [resolve('dist/cli.js'), cmd, '--config', cfgPath], {
        cwd: dir,
        encoding: 'utf8',
        windowsHide: true,
      });
      assert.equal(noOut.status, 1);
      assert.match(noOut.stderr, /requires --out/);

      const extra = cmd === 'prepare-ov-frontend' ? ['--ref-out', resolve(dir, 'ref-out')] : [];
      const missingAssets = spawnSync(
        process.execPath,
        [resolve('dist/cli.js'), cmd, '--out', resolve(dir, 'out-native'), ...extra, '--config', cfgPath],
        { cwd: dir, encoding: 'utf8', windowsHide: true },
      );
      assert.equal(missingAssets.status, 1);
      assert.match(missingAssets.stderr, /Missing runtime assets/);
      assert.doesNotMatch(missingAssets.stderr, /requires device=cuda|Unknown option/);
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('service-windows.ps1 stores npm consumer state outside node_modules, persists install options, and supports startup fallback', { skip: process.platform !== 'win32' }, async () => {
  const dir = await realpath(await mkdtemp(resolve(tmpdir(), 'sovitskit-svc-win-')));
  const appDir = resolve(dir, 'my-app');
  const pkgDir = resolve(appDir, 'node_modules/sovitskit');
  const startupDir = resolve(dir, 'startup');
  const taskName = `SovitsKitTest_${randomUUID().slice(0, 8)}`;
  const scriptDest = resolve(pkgDir, 'scripts/service-windows.ps1');
  const runSvc = (args) => spawnSync(
    'powershell',
    ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', scriptDest, ...args],
    { cwd: appDir, encoding: 'utf8', windowsHide: true },
  );
  try {
    await mkdir(resolve(pkgDir, 'scripts'), { recursive: true });
    await mkdir(resolve(pkgDir, 'dist'), { recursive: true });
    await mkdir(startupDir, { recursive: true });
    await copyFile(resolve('scripts/service-windows.ps1'), scriptDest);
    await writeFile(resolve(pkgDir, 'dist/cli.js'), '// stub cli\n');
    const cfgPath = resolve(appDir, 'sovitskit.local.json');
    await writeFile(cfgPath, JSON.stringify({ schemaVersion: 1 }, null, 2));

    // 1. Install using startup autostart mode with custom port & queue policy
    const inst = runSvc([
      'install',
      '-TaskName', taskName,
      '-ConfigPath', '.\\sovitskit.local.json',
      '-Port', '19879',
      '-BusyPolicy', 'queue',
      '-QueueCapacity', '8',
      '-AutostartMode', 'startup',
      '-StartupDir', startupDir,
    ]);
    assert.equal(inst.status, 0, inst.stderr || inst.stdout);
    const instJson = JSON.parse(inst.stdout);
    assert.equal(instJson.installed, true);
    assert.equal(instJson.autostartMethod, 'startup-shortcut');
    assert.equal(instJson.endpoint, 'http://127.0.0.1:19879');
    assert.equal(instJson.config, cfgPath);
    assert.equal(instJson.launcher, resolve(appDir, '.sovitskit/service-launcher.vbs'));
    assert.equal(instJson.logFile, resolve(appDir, '.sovitskit/logs/service.log'));
    assert.equal(instJson.controlFile, resolve(appDir, '.sovitskit/service.control.json'));
    assert.equal(instJson.startupShortcut, resolve(startupDir, `${taskName}.lnk`));

    // Never write private state into node_modules/sovitskit/.sovitskit
    const nmStateExists = await access(resolve(pkgDir, '.sovitskit')).then(() => true, () => false);
    assert.equal(nmStateExists, false);

    // Launcher uses appDir as CurrentDirectory and carries installed CLI options
    const vbs = await readFile(resolve(appDir, '.sovitskit/service-launcher.vbs'), 'utf8');
    assert.ok(vbs.includes(`shell.CurrentDirectory = "${appDir}"`), vbs);
    assert.ok(vbs.includes('--port 19879'), vbs);
    assert.ok(vbs.includes('--busy-policy queue'), vbs);
    assert.ok(vbs.includes('--queue-capacity 8'), vbs);
    assert.ok(await access(resolve(startupDir, `${taskName}.lnk`)).then(() => true, () => false));

    // 2. status with ZERO flags restores persisted port/paths/startupDir from service-install.json
    const st = runSvc(['status']);
    assert.equal(st.status, 0, st.stderr || st.stdout);
    const stJson = JSON.parse(st.stdout);
    assert.equal(stJson.endpoint, 'http://127.0.0.1:19879');
    assert.equal(stJson.config, cfgPath);
    assert.equal(stJson.logFile, resolve(appDir, '.sovitskit/logs/service.log'));
    assert.equal(stJson.controlFile, resolve(appDir, '.sovitskit/service.control.json'));
    assert.equal(stJson.startupShortcutInstalled, true);
    assert.equal(stJson.autostartMethod, 'startup-shortcut');

    // 3. uninstall with ZERO flags removes startup shortcut, launcher, and metadata
    const uninst = runSvc(['uninstall']);
    assert.equal(uninst.status, 0, uninst.stderr || uninst.stdout);
    const uninstJson = JSON.parse(uninst.stdout);
    assert.equal(uninstJson.uninstalled, true);
    assert.equal(uninstJson.removedStartupShortcut, true);
    assert.equal(await access(resolve(startupDir, `${taskName}.lnk`)).then(() => true, () => false), false);
    assert.equal(await access(resolve(appDir, '.sovitskit/service-launcher.vbs')).then(() => true, () => false), false);
    assert.equal(await access(resolve(appDir, '.sovitskit/service-install.json')).then(() => true, () => false), false);

    // 4. Auto mode succeeds regardless of elevation (Scheduled Task when elevated, Startup shortcut otherwise)
    const autoInst = runSvc([
      'install',
      '-TaskName', taskName,
      '-ConfigPath', '.\\sovitskit.local.json',
      '-Port', '19880',
      '-AutostartMode', 'auto',
      '-StartupDir', startupDir,
    ]);
    assert.equal(autoInst.status, 0, autoInst.stderr || autoInst.stdout);
    const autoJson = JSON.parse(autoInst.stdout);
    assert.equal(autoJson.installed, true);
    assert.ok(['scheduled-task', 'startup-shortcut'].includes(autoJson.autostartMethod), autoJson.autostartMethod);
  } finally {
    runSvc(['uninstall']);
    await rm(dir, { recursive: true, force: true });
  }
});
