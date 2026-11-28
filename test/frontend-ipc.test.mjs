import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { Session, init, loadConfig, doctor } from '../dist/index.js';
import { pythonEnvironment } from '../dist/config.js';

function sessionFixture(run) {
  const child = new EventEmitter();
  child.stdin = new PassThrough();
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  let ended = false;
  child.kill = () => {
    if (!ended) {
      ended = true;
      child.stdout.end();
      child.stderr.end();
      queueMicrotask(() => child.emit('close', 0, null));
    }
    return true;
  };
  child.stdin.once('finish', () => child.kill());
  child.stdin.on('data', line => {
    const command = JSON.parse(line.toString());
    const send = e => child.stdout.write(JSON.stringify({ id: command.id ?? command.cancel, ...e }) + '\n');
    setImmediate(() => run({ child, send, command }));
  });
  return new Session({ source: process.cwd(), stateDir: process.cwd(), threads: 1, timeoutMs: 1000, device: 'cpu' }, child);
}

test('strict PCM base64 validation rejects non-canonical padding, whitespace, url-safe and non-ASCII', async () => {
  const invalidCases = [
    '!!!',
    'A',
    'AA',
    'AAA',
    '====',
    'A===',
    'AA=A',
    'AB==', // non-zero low 4 pad bits
    'AAB=', // non-zero low 2 pad bits
    'AQA AAMA', // whitespace inside
    'AQACAAMA\n', // trailing newline
    'AQ-_AAMA', // url-safe base64
    'AQAC\u00e9AMA', // non-ASCII
  ];
  for (const bad of invalidCases) {
    const s = sessionFixture(({ send }) => {
      send({ event: 'pcm', sampleRate: 32000, data: bad });
      send({ event: 'done' });
    });
    try {
      const stream = s.synthesizeStream({ text: 'test' });
      await assert.rejects(
        (async () => { for await (const _ of stream) { /* drain */ } await stream.completed; })(),
        /Invalid PCM base64/,
        `Expected rejection for ${JSON.stringify(bad)}`
      );
    } finally {
      await s.close();
    }
  }
});

test('strict PCM base64 accepts empty chunk plus valid 0/1-pad PCM chunks including + and /', async () => {
  // 2 bytes [0xfb, 0xff] -> '+/8=' (1 '=' pad, low 2 bits of '8' = 60 & 3 = 0)
  // 6 bytes [0xfb, 0xef, 0xbe, 0x00, 0x01, 0x02] -> '++-+...' wait: compute via Buffer
  const b2 = Buffer.from([0xfb, 0xff]);
  const b6 = Buffer.from([0xfb, 0xef, 0xbe, 0x00, 0x01, 0x02]);
  const b4 = Buffer.from([0x12, 0x34, 0x56, 0x78]); // length 4 -> 8 chars ending with '=='
  const s = sessionFixture(({ send }) => {
    send({ event: 'pcm', sampleRate: 32000, data: '' });
    send({ event: 'pcm', sampleRate: 32000, data: b2.toString('base64') });
    send({ event: 'pcm', sampleRate: 32000, data: b4.toString('base64') });
    send({ event: 'pcm', sampleRate: 32000, data: b6.toString('base64') });
    send({ event: 'done' });
  });
  try {
    const received = [];
    const stream = s.synthesizeStream({ text: 'ok' });
    for await (const chunk of stream) received.push(chunk.pcm);
    const m = await stream.completed;
    assert.equal(m.chunks, 3);
    assert.deepEqual(Buffer.concat(received), Buffer.concat([b2, b4, b6]));
  } finally {
    await s.close();
  }
});

test('doctor checks fused encoder.plan + flow_decoder.plan SoVITS layout', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-doctor-sovits-'));
  try {
    const cfgPath = await init(dir);
    const cfg = await loadConfig(cfgPath);
    cfg.device = 'cuda';
    cfg.acceleration = 'trt-gpt-sovits';
    cfg.trtGptDirectory = resolve(dir, 'gpt');
    cfg.trtSovitsDirectory = resolve(dir, 'sovits-fused');
    await mkdir(cfg.trtSovitsDirectory, { recursive: true });
    for (const f of ['manifest.json', 'encoder.plan', 'flow_decoder.plan']) {
      await writeFile(resolve(cfg.trtSovitsDirectory, f), 'ok');
    }

    const fusedChecks = await doctor(cfg);
    const fusedSovits = fusedChecks.filter(p => p.name.startsWith('sovits/'));
    assert.deepEqual(
      fusedSovits.map(p => [p.name, p.exists]),
      [
        ['sovits/manifest.json', true],
        ['sovits/encoder.plan', true],
        ['sovits/flow_decoder.plan', true],
      ]
    );

    // Partial fused directory (flow_decoder.plan exists, encoder.plan missing)
    const partialFusedDir = resolve(dir, 'sovits-fused-partial');
    await mkdir(partialFusedDir, { recursive: true });
    await writeFile(resolve(partialFusedDir, 'flow_decoder.plan'), 'ok');
    cfg.trtSovitsDirectory = partialFusedDir;
    const partialChecks = (await doctor(cfg)).filter(p => p.name.startsWith('sovits/'));
    assert.deepEqual(
      partialChecks.map(p => [p.name, p.exists]),
      [
        ['sovits/manifest.json', false],
        ['sovits/encoder.plan', false],
        ['sovits/flow_decoder.plan', true],
      ]
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('pythonEnvironment preserves Windows architecture env vars for Python platform.machine()', () => {
  const prevArch = process.env.PROCESSOR_ARCHITECTURE;
  const prevWow = process.env.PROCESSOR_ARCHITEW6432;
  process.env.PROCESSOR_ARCHITECTURE = 'AMD64';
  process.env.PROCESSOR_ARCHITEW6432 = 'AMD64';
  try {
    const env = pythonEnvironment({});
    assert.equal(env.PROCESSOR_ARCHITECTURE, 'AMD64');
    assert.equal(env.PROCESSOR_ARCHITEW6432, 'AMD64');
  } finally {
    if (prevArch === undefined) delete process.env.PROCESSOR_ARCHITECTURE;
    else process.env.PROCESSOR_ARCHITECTURE = prevArch;
    if (prevWow === undefined) delete process.env.PROCESSOR_ARCHITEW6432;
    else process.env.PROCESSOR_ARCHITEW6432 = prevWow;
  }
});
