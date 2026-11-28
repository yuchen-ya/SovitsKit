// Pure CPU / mock tests for BERT config fields, single-engine GPT doctor(), allocator defaults, and VRAM metrics.
import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { init, loadConfig, doctor, Session } from '../dist/index.js';
import { validateConfig } from '../dist/config.js';

function launchEnvironment(device, overrides = {}) {
  const oldSpawn = childProcess.spawn;
  const previous = {};
  let captured;
  for (const key of ['CUDA_CACHE_PATH', 'PYTORCH_CUDA_ALLOC_CONF']) {
    previous[key] = process.env[key];
    delete process.env[key];
  }
  Object.assign(process.env, overrides);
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
    new Session({ device, stateDir: resolve('state'), source: process.cwd(), python: 'unused', threads: 4 });
    return captured;
  } finally {
    childProcess.spawn = oldSpawn;
    syncBuiltinESMExports();
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    child.stdout.end();
    child.stderr.end();
    child.stdin.end();
    child.emit('close', 0, null);
  }
}

test('validateConfig accepts bertDevice/bertCpuDtype and rejects invalid combinations', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-bert-cfg-'));
  try {
    const c = await loadConfig(await init(dir));
    assert.equal(c.g2pwDevice, 'cpu');
    assert.equal(c.bertCpuDtype, 'bf16');
    assert.equal(c.bertDevice, undefined);

    c.device = 'cuda';
    validateConfig(c);
    c.g2pwDevice = 'cuda';
    validateConfig(c);
    c.g2pwDevice = 'cpu';
    c.bertDevice = 'cpu';
    c.bertCpuDtype = 'bf16';
    validateConfig(c);

    c.bertCpuDtype = 'fp32';
    validateConfig(c);

    c.bertDevice = 'cuda';
    validateConfig(c);

    c.bertDevice = 'mps';
    assert.throws(() => validateConfig(c), /bertDevice/);

    c.bertDevice = 'cpu';
    c.bertCpuDtype = 'fp16';
    assert.throws(() => validateConfig(c), /bertCpuDtype/);

    c.bertCpuDtype = 'bf16';
    c.device = 'cpu';
    validateConfig(c);

    c.bertDevice = 'cuda';
    assert.throws(() => validateConfig(c), /CPU mode cannot use CUDA BERT/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('doctor() checks unified single-engine transformer.plan GPT layout', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-doctor-gpt-'));
  try {
    const c = await loadConfig(await init(dir));
    c.device = 'cuda';
    c.acceleration = 'trt-gpt';

    const unifiedDir = resolve(dir, 'gpt-unified');
    await mkdir(unifiedDir, { recursive: true });
    await writeFile(resolve(unifiedDir, 'manifest.json'), '{}');
    await writeFile(resolve(unifiedDir, 'transformer.plan'), 'plan');
    c.trtGptDirectory = unifiedDir;
    const unifiedChecks = (await doctor(c)).filter(p => p.name.startsWith('gpt/'));
    assert.deepEqual(
      unifiedChecks.map(p => [p.name, p.exists]),
      [['gpt/manifest.json', true], ['gpt/transformer.plan', true]],
    );

    const missingDir = resolve(dir, 'gpt-missing');
    await mkdir(missingDir, { recursive: true });
    await writeFile(resolve(missingDir, 'manifest.json'), '{}');
    c.trtGptDirectory = missingDir;
    const missingChecks = (await doctor(c)).filter(p => p.name.startsWith('gpt/'));
    assert.deepEqual(
      missingChecks.map(p => [p.name, p.exists]),
      [['gpt/manifest.json', true], ['gpt/transformer.plan', false]],
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('CUDA launch injects default PYTORCH_CUDA_ALLOC_CONF while respecting explicit overrides and CPU mode', () => {
  const cudaDefault = launchEnvironment('cuda');
  assert.equal(cudaDefault.PYTORCH_CUDA_ALLOC_CONF, 'max_split_size_mb:32,garbage_collection_threshold:0.6');

  const cudaOverride = launchEnvironment('cuda', { PYTORCH_CUDA_ALLOC_CONF: 'expandable_segments:True' });
  assert.equal(cudaOverride.PYTORCH_CUDA_ALLOC_CONF, 'expandable_segments:True');

  const cpuEnv = launchEnvironment('cpu');
  assert.equal(cpuEnv.PYTORCH_CUDA_ALLOC_CONF, undefined);
});

test('Session forwards torchReservedBytes and torchAllocatedBytes from done event', async () => {
  const dir = await mkdtemp(resolve(tmpdir(), 'sovitskit-metrics-vram-'));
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
    const cmd = JSON.parse(line.toString());
    setImmediate(() => {
      child.stdout.write(JSON.stringify({ id: cmd.id, event: 'pcm', sampleRate: 32000, data: 'AAA=' }) + '\n');
      child.stdout.write(JSON.stringify({
        id: cmd.id,
        event: 'done',
        torchPeakAllocatedBytes: 123456,
        torchAllocatedDeltaBytes: 0,
        torchReservedBytes: 987654,
        torchAllocatedBytes: 111222,
      }) + '\n');
    });
  });
  const session = new Session({ source: dir, stateDir: dir, threads: 1, timeoutMs: 1000, device: 'cuda' }, child);
  try {
    const m = await session.synthesize({ text: 'test' }, resolve(dir, 'out.wav'));
    assert.equal(m.torchReservedBytes, 987654);
    assert.equal(m.torchAllocatedBytes, 111222);
    assert.equal(m.torchPeakAllocatedBytes, 123456);
  } finally {
    await session.close();
    await rm(dir, { recursive: true, force: true });
  }
});
