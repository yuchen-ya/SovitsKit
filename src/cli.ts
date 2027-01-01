#!/usr/bin/env node
import { writeFile, readFile, access, mkdir, rename, stat, appendFile, unlink } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { createServer as createNetServer, createConnection, type Server as NetServer } from 'node:net';
import { randomBytes, createHash, timingSafeEqual } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { tmpdir } from 'node:os';
import { resolve, dirname } from 'node:path';
import { libraryPath, manageVoices, playLive, playWav, renderViaServer, serverPlayback, synthesisRequest } from './voice-cli.js';
import { validateSpeechInput } from './request.js';
import { pythonEnvironment } from './config.js';
import {
  Session,
  SupervisedSession,
  createLocalServer,
  init,
  doctor,
  loadConfig,
  fingerprint,
  VoicePool,
  VoiceLibrary,
  WasapiPlayer,
  type BusyPolicy,
  type SessionLike,
} from './index.js';

const help = `SovitsKit (Windows x64)
  voices list | show NAME | remove NAME
  voices add NAME --config FILE [--prepare-config FILE]
  voices add-emotion NAME LABEL --ref DIRECTORY
  voices add-emotion NAME LABEL --audio WAV --text TRANSCRIPT [--prepare-config FILE]
  voices remove-emotion NAME LABEL
  voices preview NAME [--emotion LABEL] [--text TEXT] [--out WAV] [--play]
  synth --voice NAME (--text TEXT | --request FILE) --out WAV [--play]
        [--emotion LABEL] [--pause-ms N] [--server http://127.0.0.1:9879]
  synth --wasapi --text TEXT [--out WAV] [--player-python EXE] [--server URL]
  voices preview NAME --wasapi [--player-python EXE] [--server URL]
  WASAPI streams to the default Windows output. Install requirements/playback.txt in the player Python.
  serve --voices [--voice DEFAULT] [--keep NAME,NAME] [--voice-idle-ms 300000]
  Library: --library DIR or SOVITSKIT_VOICES_DIR, default %LOCALAPPDATA%/SovitsKit/voices.
  Preview plays unless --out is given. Removing a name preserves its model and recordings.
  init                          create ignored local config; never overwrite
  doctor [--config file]         check configured local assets (no model load)
  prepare-trt-speaker --out PLAN --config file  export/validate a private speaker engine
  prepare-trt-gpt --out DIRECTORY --config file  export/validate unified dual-profile FP16 GPT engine
  prepare-trt-sovits --out DIRECTORY --config file  export/validate acoustic encoder & fused flow-decoder engines
  prepare-ggml-gpt --out DIRECTORY --config file  export/validate ggml-vulkan GPT weights (CPU/iGPU)
  prepare-ov-sovits --out DIRECTORY --config file [--from-onnx DIR]  export/validate OpenVINO SoVITS ONNX (CPU/iGPU)
  prepare-ov-frontend --out DIRECTORY [--ref-out DIR] --config file  export/validate OpenVINO 22L BERT, G2PW & native ref
  prepare-igpu-native --out DIRECTORY --config file [--from-onnx DIR]  export all zero-PyTorch iGPU native artifacts
  serve [--host 127.0.0.1] [--port 9879] [--config file]
        [--supervised] [--warmup] [--busy-policy reject|queue|preempt]
        [--queue-capacity N] [--idle-timeout-ms N]
        [--log-file PATH] [--control-file PATH]
  serve-stop --control-file PATH  gracefully stop a running serve instance via named pipe
  synth --text TEXT --out WAV [--stream] [--config file]
  bench --text TEXT --out PREFIX [--runs 3] [--stream] [--config file]
Options: --seed 9001 --top-k 5 --top-p 0.8 --temperature 0.7 --language zh
bench: one fresh process and repeated requests in the same process; writes JSON + WAV.
No model downloads or GPU auto-selection. Accelerated modules depend on the selected mode.`;

const LOG_MAX_BYTES = 5 * 1024 * 1024;
const LOG_BACKUPS = 3;

function privateRuntimeError(error: unknown): never {
  if (process.env.SOVITSKIT_WORKER_STDERR === '1') throw error;
  throw new Error('Inference failed. Run doctor to check assets, or enable SOVITSKIT_WORKER_STDERR=1 for private diagnostics.');
}

class RotatingLogger {
  private queue: Promise<void> = Promise.resolve();
  private readonly filePath?: string;

  constructor(filePath?: string) {
    this.filePath = filePath ? resolve(filePath) : undefined;
  }

  log(level: 'info' | 'warn' | 'error', event: string, fields: Record<string, unknown> = {}) {
    if (!this.filePath) return;
    const line = JSON.stringify({ ts: new Date().toISOString(), level, event, ...fields }) + '\n';
    this.queue = this.queue.then(() => this.writeLine(line)).catch(() => {});
  }

  async flush(): Promise<void> {
    await this.queue;
  }

  private async writeLine(line: string): Promise<void> {
    if (!this.filePath) return;
    await mkdir(dirname(this.filePath), { recursive: true });
    const info = await stat(this.filePath).catch(() => null);
    if (info && info.size + Buffer.byteLength(line, 'utf8') > LOG_MAX_BYTES) {
      await this.rotate();
    }
    await appendFile(this.filePath, line, 'utf8');
  }

  private async rotate(): Promise<void> {
    if (!this.filePath) return;
    await unlink(`${this.filePath}.${LOG_BACKUPS}`).catch(() => {});
    for (let i = LOG_BACKUPS - 1; i >= 1; i--) {
      await rename(`${this.filePath}.${i}`, `${this.filePath}.${i + 1}`).catch(() => {});
    }
    await rename(this.filePath, `${this.filePath}.1`).catch(() => {});
  }
}

interface ControlRecord {
  pid: number;
  pipe: string;
  token: string;
  url?: string;
  state: string;
}

function pipeNameForControlFile(controlPath: string): string {
  const hash = createHash('sha256').update(resolve(controlPath).toLowerCase()).digest('hex').slice(0, 24);
  return `\\\\.\\pipe\\sovitskit-ctl-${hash}`;
}

function tokensEqual(a: unknown, b: string): boolean {
  if (typeof a !== 'string' || a.length !== b.length) return false;
  return timingSafeEqual(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8'));
}

async function probePipeAlive(pipe: string, timeoutMs = 1500): Promise<boolean> {
  return new Promise<boolean>(resolvePromise => {
    let settled = false;
    const done = (alive: boolean) => {
      if (settled) return;
      settled = true;
      socket.destroy();
      resolvePromise(alive);
    };
    const socket = createConnection(pipe);
    socket.setTimeout(timeoutMs, () => done(true));
    socket.once('connect', () => {
      socket.write(JSON.stringify({ command: 'ping' }) + '\n');
    });
    socket.on('data', () => done(true));
    socket.once('error', () => done(false));
    socket.once('end', () => done(true));
  });
}

async function stopByControlFile(controlPath: string): Promise<void> {
  const resolved = resolve(controlPath);
  const saved = JSON.parse((await readFile(resolved, 'utf8')).replace(/^\uFEFF/, '')) as ControlRecord;
  if (!saved || typeof saved.pipe !== 'string' || typeof saved.token !== 'string') {
    throw new Error('Invalid control file record');
  }
  await new Promise<void>((resolvePromise, reject) => {
    const socket = createConnection(saved.pipe);
    let result = '';
    socket.setTimeout(30000, () => socket.destroy(new Error('Graceful stop timed out; no process was killed')));
    socket.once('connect', () => socket.write(JSON.stringify({ token: saved.token, command: 'stop' }) + '\n'));
    socket.on('data', chunk => { result += chunk.toString('utf8'); });
    socket.once('error', err => reject(new Error(`No running service responded on control pipe (${err.message})`)));
    socket.once('end', () => (result.trim() === 'stopped' ? resolvePromise() : reject(new Error('Stop was not acknowledged'))));
  });
  console.log(JSON.stringify({ stopped: true, controlFile: resolved }));
}

async function acquireControlFile(controlPath: string): Promise<{ resolved: string; pipe: string; token: string }> {
  const resolved = resolve(controlPath);
  await mkdir(dirname(resolved), { recursive: true });
  const pipe = pipeNameForControlFile(resolved);
  const token = randomBytes(32).toString('hex');
  const record: ControlRecord = { pid: process.pid, pipe, token, state: 'starting' };
  try {
    await writeFile(resolved, JSON.stringify(record, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    return { resolved, pipe, token };
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err;
    let existing: Partial<ControlRecord> | null = null;
    try {
      existing = JSON.parse((await readFile(resolved, 'utf8')).replace(/^\uFEFF/, '')) as Partial<ControlRecord>;
    } catch {
      existing = null;
    }
    if (existing?.pipe && (await probePipeAlive(existing.pipe))) {
      throw new Error('Another SovitsKit service instance is already running for this control file');
    }
    // Stale control record from an exited process; replace atomically after unlink.
    await unlink(resolved).catch(() => {});
    await writeFile(resolved, JSON.stringify(record, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    return { resolved, pipe, token };
  }
}

async function startControlPipe(pipe: string, token: string, onStop: () => Promise<void>): Promise<NetServer> {
  const server = createNetServer(socket => {
    let input = '';
    socket.setTimeout(5000, () => socket.destroy());
    socket.on('data', chunk => {
      input += chunk.toString('utf8');
      if (input.length > 1024) { socket.destroy(); return; }
      if (!input.includes('\n')) return;
      socket.removeAllListeners('data');
      try {
        const msg = JSON.parse(input) as { command?: unknown; token?: unknown };
        if (msg.command === 'ping') {
          socket.end('alive\n');
          return;
        }
        if (msg.command !== 'stop' || !tokensEqual(msg.token, token)) {
          socket.destroy();
          return;
        }
        socket.setTimeout(0);
        void onStop().then(
          () => socket.end('stopped\n'),
          () => socket.destroy(),
        );
      } catch {
        socket.destroy();
      }
    });
  });
  await new Promise<void>((resolvePromise, reject) => {
    server.once('error', reject);
    server.listen(pipe, () => {
      server.off('error', reject);
      resolvePromise();
    });
  });
  return server;
}

const BOOLEAN_FLAGS = new Set(['--stream', '--check-cancel', '--supervised', '--warmup', '--play', '--voices', '--wasapi']);
const ALLOWED_FLAGS = new Set([
  '--config', '--text', '--out', '--stream', '--runs', '--seed', '--top-k', '--top-p', '--temperature',
  '--voice', '--voices', '--library', '--emotion', '--pause-ms', '--request', '--play',
  '--server', '--keep', '--voice-idle-ms', '--prepare-config', '--ref', '--audio', '--wasapi', '--player-python',
  '--language', '--check-cancel', '--host', '--port',
  '--supervised', '--warmup', '--busy-policy', '--queue-capacity', '--idle-timeout-ms',
  '--log-file', '--control-file', '--from-onnx', '--ref-out',
]);

async function main() {
  const args = process.argv.slice(2);
  let command = args.shift();
  const action = command === 'voices' ? args.shift() ?? 'list' : undefined;
  const positional: string[] = [];
  if (action) while (args.length && !args[0]!.startsWith('--')) positional.push(args.shift()!);
  const flags = new Map<string, string>();
  for (let i = 0; i < args.length; i++) {
    const k = args[i]!;
    if (!k.startsWith('--')) throw new Error(`Unexpected argument ${k}`);
    if (BOOLEAN_FLAGS.has(k)) {
      flags.set(k, 'true');
    } else {
      const v = args[++i];
      if (!v || v.startsWith('--')) throw new Error(`Value required for ${k}`);
      flags.set(k, v);
    }
  }
  for (const k of flags.keys()) if (!ALLOWED_FLAGS.has(k)) throw new Error(`Unknown option ${k}`);
  if (!command || command === 'help' || command === '--help') { console.log(help); return; }
  if (action === '--help' || action === 'help') { console.log(help); return; }
  const wasapi = flags.has('--wasapi');
  if (wasapi && command !== 'synth' && action !== 'preview') throw new Error('--wasapi requires synth or voices preview');
  if (flags.has('--player-python') && !wasapi) throw new Error('--player-python requires --wasapi');
  if (wasapi && flags.has('--play')) throw new Error('Choose --wasapi for streaming or --play for WAV playback');
  if (action && action !== 'preview') {
    console.log(JSON.stringify(await manageVoices(action,positional,flags),null,2));
    return;
  }
  const temporaryPreview = action === 'preview' && !flags.has('--out') && !wasapi;
  if (action === 'preview') {
    if (positional.length !== 1 || flags.has('--voice')) throw new Error('Usage: voices preview NAME [--emotion LABEL] [--out WAV]');
    command = 'synth';
    flags.set('--voice',positional[0]!);
    if (!flags.has('--text') && !flags.has('--request')) flags.set('--text','你好，很高兴见到你。');
    if (temporaryPreview) {
      flags.set('--out',resolve(tmpdir(),'sovitskit-preview-'+randomBytes(8).toString('hex')+'.wav'));
      flags.set('--play','true');
    }
  }
  const playOutput = async (out:string) => {
    if (!flags.has('--play')) return;
    try { await playWav(out); }
    finally { if (temporaryPreview) await unlink(out); }
  };
  const voice = flags.get('--voice');
  const library = new VoiceLibrary(libraryPath(flags));
  if (flags.has('--config') && (voice || flags.has('--voices') || flags.has('--server'))) throw new Error('Choose either --config or a library / server');
  if (flags.has('--voices') && command !== 'serve') throw new Error('--voices is for serve');
  if ((flags.has('--keep') || flags.has('--voice-idle-ms')) && !flags.has('--voices')) throw new Error('Use serve --voices to configure resident voices');
  if ((flags.has('--server') || flags.has('--play')) && command !== 'synth') throw new Error('--server and --play require synth or voices preview');
  if (voice && !['doctor','serve','synth','bench'].includes(command)) throw new Error('--voice requires doctor, serve, synth or bench');
  const selectedConfig = () => voice ? library.get(voice) : loadConfig(flags.get('--config') ?? 'sovitskit.local.json');
  if (command === 'init') { console.log(await init(process.cwd())); return; }
  if (command === 'serve-stop') {
    const controlFile = flags.get('--control-file');
    if (!controlFile) throw new Error('serve-stop requires --control-file');
    await stopByControlFile(controlFile);
    return;
  }
  const validCommands = [
    'doctor', 'serve', 'synth', 'bench',
    'prepare-trt-speaker', 'prepare-trt-gpt', 'prepare-trt-sovits',
    'prepare-ggml-gpt', 'prepare-ov-sovits', 'prepare-ov-frontend', 'prepare-igpu-native',
  ];
  if (!validCommands.includes(command)) throw new Error(`Unknown command ${command}`);

  if (command === 'serve') {
    const host = flags.get('--host') ?? '127.0.0.1';
    const port = Number(flags.get('--port') ?? 9879);
    const busyPolicy = (flags.get('--busy-policy') ?? 'reject') as BusyPolicy;
    const queueCapacityRaw = flags.get('--queue-capacity');
    const idleTimeoutRaw = flags.get('--idle-timeout-ms');
    if (!['127.0.0.1', '::1', 'localhost'].includes(host)) throw new Error('Local service must bind to loopback');
    if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error('Invalid port');
    if (!['reject', 'queue', 'preempt'].includes(busyPolicy)) throw new Error('busyPolicy must be reject, queue, or preempt');
    const queueCapacity = queueCapacityRaw !== undefined ? Number(queueCapacityRaw) : (busyPolicy === 'queue' ? 4 : 0);
    if (!Number.isInteger(queueCapacity) || queueCapacity < 0 || queueCapacity > 128) throw new Error('Invalid --queue-capacity');
    if (busyPolicy !== 'queue' && queueCapacityRaw !== undefined && queueCapacity !== 0) throw new Error('--queue-capacity is only valid with --busy-policy queue');
    const idleTimeoutMs = idleTimeoutRaw !== undefined ? Number(idleTimeoutRaw) : 60000;
    if (!Number.isInteger(idleTimeoutMs) || idleTimeoutMs < 100) throw new Error('Invalid --idle-timeout-ms');

    const configs = flags.has('--voices') ? await library.all() : undefined;
    const defaultVoice = voice ?? configs?.keys().next().value;
    const c = configs ? configs.get(defaultVoice ?? '') : await selectedConfig();
    if (!c) throw new Error('No matching default voice. Check voices list and --voice NAME');
    if (process.platform !== 'win32') throw new Error('SovitsKit requires Windows');
    const supervised = flags.has('--supervised');
    const warmup = flags.has('--warmup');
    const logger = new RotatingLogger(flags.get('--log-file'));
    const controlFileArg = flags.get('--control-file');

    let controlMeta: { resolved: string; pipe: string; token: string } | undefined;
    let controlServer: NetServer | undefined;
    let session: SessionLike | undefined;
    let service: Awaited<ReturnType<typeof createLocalServer>> | undefined;
    let stopping = false;
    let resolveStopped!: () => void;
    let rejectStopped!: (e: Error) => void;
    const stopped = new Promise<void>((res, rej) => { resolveStopped = res; rejectStopped = rej; });

    const shutdown = async () => {
      if (stopping) return stopped;
      stopping = true;
      logger.log('info', 'service.stopping');
      try {
        try { await service?.close(); } finally { await session?.close(); }
        resolveStopped();
      } catch (e) {
        rejectStopped(e instanceof Error ? e : new Error(String(e)));
      }
      return stopped;
    };

    const onSignal = () => { void shutdown().catch(e => logger.log('error', 'service.stop_error', { message: e.message })); };
    process.once('SIGINT', onSignal);
    process.once('SIGTERM', onSignal);

    try {
      if (controlFileArg) {
        controlMeta = await acquireControlFile(controlFileArg);
        controlServer = await startControlPipe(controlMeta.pipe, controlMeta.token, shutdown);
      }
      logger.log('info', 'service.starting', { supervised, warmup, busyPolicy, queueCapacity, idleTimeoutMs, device: c.device, acceleration: c.acceleration ?? 'none' });

      if (configs) {
        session = await VoicePool.start(configs, {
          defaultVoice, supervised, warmup,
          keep: flags.get('--keep')?.split(',').map(name=>name.trim()),
          idleMs: Number(flags.get('--voice-idle-ms') ?? 300000),
        });
      } else if (supervised) {
        session = await SupervisedSession.start(c, {
          warmupOnStart: warmup,
          onEvent: ev => logger.log(ev.type === 'failed' ? 'error' : ev.type === 'recovering' ? 'warn' : 'info', `supervisor.${ev.type}`, { status: ev.status, restartCount: ev.restartCount, reason: ev.reason ?? null }),
        }).catch(privateRuntimeError);
      } else {
        const raw = await Session.start(c).catch(privateRuntimeError);
        if (warmup && !stopping) {
          const wStream = raw.synthesizeStream({ text: c.reference?.text ?? '你好。', language: c.reference?.language ?? 'zh', streaming: true });
          for await (const _chunk of wStream) { /* discard warmup PCM */ }
          await wStream.completed;
        }
        session = raw;
      }

      if (stopping) return;
      service = await createLocalServer(session, { host, port, busyPolicy, queueCapacity, idleTimeoutMs });
      if (controlMeta) {
        await writeFile(controlMeta.resolved, JSON.stringify({ pid: process.pid, pipe: controlMeta.pipe, token: controlMeta.token, url: service.url, state: 'ready' }, null, 2) + '\n', { mode: 0o600 });
      }
      const announcement = {
        url: service.url,
        ...(configs ? {defaultVoice,voices:[...configs.keys()]} : {}),
        model: 'default',
        stream: 'POST /v1/audio/speech',
        cancel: 'POST /v1/audio/cancel',
        health: 'GET /health',
        supervised,
        warmup,
        busyPolicy,
        queueCapacity,
        idleTimeoutMs,
      };
      logger.log('info', 'service.ready', announcement);
      console.log(JSON.stringify(announcement));
      service.server.once('close', () => { if (!stopping) resolveStopped(); });
      await stopped;
    } finally {
      process.off('SIGINT', onSignal);
      process.off('SIGTERM', onSignal);
      let failure: unknown;
      try { await service?.close(); } catch (e) { failure = e; }
      try { await session?.close(); } catch (e) { failure ??= e; }
      controlServer?.close();
      if (controlMeta && !failure) {
        try {
          const current = JSON.parse((await readFile(controlMeta.resolved, 'utf8')).replace(/^\uFEFF/, '')) as Partial<ControlRecord>;
          if (current.token === controlMeta.token) await unlink(controlMeta.resolved);
        } catch { /* ignore */ }
      }
      logger.log('info', 'service.stopped');
      await logger.flush();
      if (failure) throw failure;
    }
    return;
  }

  if (wasapi) {
    const server = flags.get('--server');
    const config = server ? undefined : await selectedConfig();
    const out = flags.get('--out');
    if (out && await stat(out).catch(e => { if (e.code !== 'ENOENT') throw e; })) {
      throw new Error('Output already exists. Choose a new --out path.');
    }
    flags.set('--stream','true');
    const request = await synthesisRequest(flags);
    const python = flags.get('--player-python') ?? process.env.SOVITSKIT_PLAYER_PYTHON ?? config?.python ?? 'python';
    const player = new WasapiPlayer({python});
    const controller = new AbortController();
    const interrupt = () => controller.abort();
    process.once('SIGINT', interrupt);
    let session: Session | undefined;
    try {
      await player.open();
      const {signal} = controller;
      if (config) session = await Session.start(config).catch(privateRuntimeError);
      const source = session ? session.synthesizeStream(request,{signal}) : await serverPlayback(server!,voice,request,signal);
      const result = await playLive(player, source, signal, out);
      console.log(JSON.stringify({voice, output:out, ...result}));
    } finally {
      process.off('SIGINT', interrupt);
      controller.abort();
      await Promise.all([player.close(),session?.close()]);
    }
    return;
  }
  if (flags.has('--server')) {
    const out = flags.get('--out');
    if (!out) throw new Error('--out is required');
    const result = await renderViaServer(flags.get('--server')!,voice,await synthesisRequest(flags),out);
    if (!temporaryPreview) console.log(JSON.stringify(result));
    await playOutput(out);
    return;
  }
  const c = await selectedConfig();
  if (command.startsWith('prepare-trt-')) {
    if (c.device !== 'cuda' || !flags.get('--out')) throw new Error(`${command} requires device=cuda and --out`);
    const missing = (await doctor({ ...c, acceleration: 'none' })).filter(p => !p.exists);
    if (missing.length) throw new Error(`Missing runtime assets: ${missing.map(p => p.name).join(', ')}; run doctor before engine preparation.`);
    const helper = fileURLToPath(new URL(command === 'prepare-trt-gpt' ? '../python/prepare_trt_ar.py' : command === 'prepare-trt-sovits' ? '../python/prepare_trt_sovits.py' : '../python/prepare_trt_speaker.py', import.meta.url));
    const child = spawn(c.python, ['-B', '-u', helper, resolve(flags.get('--out')!)], { cwd: c.source, windowsHide: true, env: pythonEnvironment({ PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', PYTHONDONTWRITEBYTECODE: '1' }) });
    child.stdout.pipe(process.stdout); child.stderr.pipe(process.stderr); child.stdin.on('error', () => {}); child.stdin.end(JSON.stringify(c) + '\n');
    const code = await new Promise<number | null>((resolvePromise, reject) => { child.once('error', reject); child.once('close', resolvePromise); });
    if (code !== 0) throw new Error(`TRT preparation failed (${code}); inspect stderr; no unvalidated engine should be used`);
    return;
  }

  if (command === 'prepare-ggml-gpt' || command === 'prepare-ov-sovits' || command === 'prepare-ov-frontend' || command === 'prepare-igpu-native') {
    const outDir = flags.get('--out');
    if (!outDir) throw new Error(`${command} requires --out`);
    const missing = (await doctor({ ...c, acceleration: 'none', ggmlBinDirectory: undefined })).filter(p => !p.exists);
    if (missing.length) throw new Error(`Missing runtime assets: ${missing.map(p => p.name).join(', ')}; run doctor before engine preparation.`);
    const runPrepHelper = async (scriptRelPath: string, extraArgs: string[], label: string) => {
      const helper = fileURLToPath(new URL(scriptRelPath, import.meta.url));
      const prepEnv: NodeJS.ProcessEnv = {
        PYTHONUTF8: '1',
        PYTHONIOENCODING: 'utf-8',
        PYTHONDONTWRITEBYTECODE: '1',
        CUDA_VISIBLE_DEVICES: '',
        VK_LOADER_LAYERS_DISABLE: '~implicit~',
      };
      if (c.ggmlBinDirectory) prepEnv.SOVITSKIT_GGML_BIN_DIR = c.ggmlBinDirectory;
      const child = spawn(c.python, ['-B', '-u', helper, ...extraArgs], { cwd: c.source ?? c.stateDir, windowsHide: true, env: pythonEnvironment(prepEnv) });
      child.stdout.pipe(process.stdout); child.stderr.pipe(process.stderr); child.stdin.on('error', () => {}); child.stdin.end(JSON.stringify(c) + '\n');
      const code = await new Promise<number | null>((resolvePromise, reject) => { child.once('error', reject); child.once('close', resolvePromise); });
      if (code !== 0) throw new Error(`${label} failed (${code}); inspect stderr; no unvalidated artifact should be used`);
    };

    const resolvedOut = resolve(outDir);
    const fromOnnx = flags.get('--from-onnx');
    const refOut = flags.get('--ref-out');
    if (command === 'prepare-ggml-gpt') {
      await runPrepHelper('../python/prepare_ggml_gpt.py', [resolvedOut], command);
    } else if (command === 'prepare-ov-sovits') {
      const extra = [resolvedOut, ...(fromOnnx ? ['--from-onnx', resolve(fromOnnx)] : [])];
      await runPrepHelper('../python/prepare_ov_sovits.py', extra, command);
    } else if (command === 'prepare-ov-frontend') {
      const extra = [resolvedOut, ...(refOut ? ['--ref-out', resolve(refOut)] : [])];
      await runPrepHelper('../python/prepare_ov_frontend.py', extra, command);
    } else {
      const gptOut = resolve(resolvedOut, 'ggml-gpt');
      const sovitsOut = resolve(resolvedOut, 'ov-sovits');
      const frontendOut = resolve(resolvedOut, 'ov-frontend');
      const referenceOut = resolve(resolvedOut, 'reference');
      await runPrepHelper('../python/prepare_ggml_gpt.py', [gptOut], 'prepare-ggml-gpt');
      await runPrepHelper('../python/prepare_ov_sovits.py', [sovitsOut, ...(fromOnnx ? ['--from-onnx', resolve(fromOnnx)] : [])], 'prepare-ov-sovits');
      await runPrepHelper('../python/prepare_ov_frontend.py', [frontendOut, '--ref-out', referenceOut], 'prepare-ov-frontend');
      console.log(JSON.stringify({
        prepared: true,
        ggmlGptDirectory: gptOut,
        ovSovitsDirectory: sovitsOut,
        ovFrontendDirectory: frontendOut,
        referenceNativePath: referenceOut,
      }, null, 2));
    }
    return;
  }

  if (command === 'doctor') {
    const checks = await doctor(c);
    const bertDevice = c.bertDevice ?? (c.device === 'cuda' ? 'cuda' : 'cpu');
    console.log(JSON.stringify({
      platform: process.platform,
      node: process.version,
      backend: c.backend,
      device: c.device,
      acceleration: c.acceleration ?? 'none',
      g2pwDevice: c.g2pwDevice ?? 'cpu',
      bertDevice,
      bertCpuDtype: bertDevice === 'cpu' ? (c.bertCpuDtype ?? 'bf16') : null,
      ...(c.ovSovitsDevice !== undefined ? { ovSovitsDevice: c.ovSovitsDevice } : {}),
      ...(c.ovSovitsPrecision !== undefined ? { ovSovitsPrecision: c.ovSovitsPrecision } : {}),
      ...(c.ovBertPrecision !== undefined ? { ovBertPrecision: c.ovBertPrecision } : {}),
      ...(c.ovThreads !== undefined ? { ovThreads: c.ovThreads } : {}),
      ...(c.gptPrefillDevice !== undefined ? { gptPrefillDevice: c.gptPrefillDevice } : {}),
      ...(c.acceleration === 'ggml-ov-native' && { autoTune: c.autoTune ?? (c.ggmlDevice === 'cpu' ? false : 'eco') }),
      ...(c.pipelineOverlap !== undefined ? { pipelineOverlap: c.pipelineOverlap } : {}),
      checks,
    }, null, 2));
    if (checks.some(p => !p.exists)) process.exitCode = 1;
    return;
  }

  if (process.platform !== 'win32') throw new Error('SovitsKit requires Windows');
  const out = flags.get('--out');
  if (!out) throw new Error('--out is required');
  if (voice && !flags.has('--request') && c.acceleration === 'ggml-ov-native') flags.set('--stream','true');
  const request = await synthesisRequest(flags);
  validateSpeechInput(request,c);
  if (command === 'synth') {
    const exists = await stat(out).catch(error => { if (error.code !== 'ENOENT') throw error; });
    if (exists) throw new Error('Output already exists. Choose a new --out path.');
  }
  if (request.streaming && c.acceleration === 'cuda-graph') throw new Error('CUDA Graph is non-stream only; select acceleration=none for --stream');
  const runs = command === 'bench' ? Number(flags.get('--runs') ?? 3) : 1; if (!Number.isInteger(runs) || runs < 1 || runs > 201) throw new Error('--runs must be 1..201');
  const start = performance.now(); const session = await (command === 'synth' ? Session.start(c).catch(privateRuntimeError) : Session.start(c)); const startupMs = performance.now() - start;
  try {
    if (command === 'synth') {
      const m = await session.synthesize(request, out).catch(privateRuntimeError);
      const { device, igpuDevice, packages, accelerationRequested, trtModules, ggmlModules, ovModules, torchModules, zeroTorch, ovBertPrecision, pipelineOverlap } = session.runtimeInfo;
      const { chunks, pcmBytes, sampleRate, audioSeconds, requestToFirstPcmMs, totalMs, accelerationUsed } = m;
      if (!temporaryPreview) console.log(JSON.stringify({
        schemaVersion: 1,
        startupMs, output:resolve(out), voice,
        runtime: { device, ...(igpuDevice ? { igpuDevice } : {}), ...(typeof zeroTorch === 'boolean' ? { zeroTorch } : {}), ...(ovBertPrecision ? { ovBertPrecision } : {}), ...(typeof pipelineOverlap === 'boolean' ? { pipelineOverlap } : {}), packages, accelerationRequested, trtModules, ...(ggmlModules ? { ggmlModules } : {}), ...(ovModules ? { ovModules } : {}), torchModules },
        results: [{ chunks, pcmBytes, sampleRate, audioSeconds, requestToFirstPcmMs, totalMs, accelerationUsed,
          fallbackReason: m.fallbackReason ? 'Backend fallback' : null, processStartToFirstPcmMs: startupMs + requestToFirstPcmMs }],
      }, null, 2));
      await playOutput(out);
      return;
    }
    await writeFile(`${out}.start.json`, JSON.stringify({ runtime: session.runtimeInfo }, null, 2) + '\n', { flag: 'wx' });
    const results = [];
    for (let i = 0; i < runs; i++) { const path = `${out}.${i}.wav`; const metrics = await session.synthesize(request, path); results.push({ run: i, state: i === 0 ? 'fresh-process-first-request' : 'same-process-warm-request', output: resolve(path), ...metrics, processStartToFirstPcmMs: i === 0 ? startupMs + metrics.requestToFirstPcmMs : null }); }
    let cancellation;
    if (flags.has('--check-cancel')) {
      const cancelledPath = `${out}.cancel.wav`;
      const pending = session.synthesize(request, cancelledPath).then(() => ({ rejected: false, message: null }), e => ({ rejected: true, message: String(e.message) }));
      await new Promise(r => setTimeout(r, 50)); const t = performance.now(); const acknowledged = await session.cancel();
      cancellation = { requestedAfterMs: 50, acknowledged, requestCancelAckMs: performance.now() - t, ...await pending, outputExists: await access(cancelledPath).then(() => true, () => false), partialExists: await access(`${cancelledPath}.part`).then(() => true, () => false), recovery: await session.synthesize(request, `${out}.recovery.wav`) };
    }
    const report = { schemaVersion: 1, recordedAt: new Date().toISOString(), startupMs, runtime: session.runtimeInfo, provenance: await fingerprint(c), request, results, cancellation, memoryNote: 'Torch allocator metrics only; not total device/process VRAM. Use external sampled nvidia-smi/NVML for peak process VRAM and idle delta.' };
    await writeFile(`${out}.json`, JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
    console.log(JSON.stringify(report, null, 2));
  } finally { await session.close(); }
}
main().catch(e => { console.error(`SovitsKit: ${e instanceof Error ? e.message : e}`); process.exitCode = 1; });
