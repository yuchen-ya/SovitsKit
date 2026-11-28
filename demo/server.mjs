// SovitsKit 开源性能对比与实机测速 Demo 后端（零外部依赖，纯 Node 22 原生 HTTP）
import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import os from 'node:os';

const execFileAsync = promisify(execFile);
const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, '..');
const PORT = Number(process.env.DEMO_PORT || 9890);
const HOST = '127.0.0.1';

const AUDIO_DIR = process.env.SOVITSKIT_DEMO_AUDIO_DIR
  ? resolve(ROOT, process.env.SOVITSKIT_DEMO_AUDIO_DIR)
  : resolve(ROOT, '.sovitskit/outputs/demo');

const AUDIO_FILES = {
  official_cuda: resolve(AUDIO_DIR, 'official_cuda.wav'),
  tier_a: resolve(AUDIO_DIR, 'tier_a.wav'),
  tier_b: resolve(AUDIO_DIR, 'tier_b.wav'),
  official_cpu: resolve(AUDIO_DIR, 'official_cpu.wav'),
  sovitskit_cpu: resolve(AUDIO_DIR, 'sovitskit_cpu.wav'),
  igpu_native_bf16: resolve(ROOT, '.sovitskit/igpu-verify-native/bench-bf16-ov.1.wav'),
  igpu_native_f32: resolve(ROOT, '.sovitskit/igpu-verify-native/bench-f32-ov.1.wav'),
  igpu_r1_bf16: resolve(ROOT, '.sovitskit/igpu-verify/bench-bf16.1.wav'),
};

function resolveLiveConfigPath() {
  const candidates = [
    process.env.SOVITSKIT_DEMO_CONFIG ? resolve(ROOT, process.env.SOVITSKIT_DEMO_CONFIG) : null,
    resolve(ROOT, 'sovitskit.local.json'),
  ].filter(Boolean);
  return candidates.find(p => existsSync(p)) || null;
}

function resolveIgpuConfigPath(precision = 'bf16') {
  const primaryNative = precision === 'f32'
    ? resolve(ROOT, '.sovitskit/igpu-verify-native/config-native-f32.json')
    : resolve(ROOT, '.sovitskit/igpu-verify-native/config-native-bf16.json');
  const fallbackNative = precision === 'f32'
    ? resolve(ROOT, '.sovitskit/igpu-verify-native/config-native-bf16.json')
    : resolve(ROOT, '.sovitskit/igpu-verify-native/config-native-f32.json');
  const candidates = [
    process.env.SOVITSKIT_DEMO_IGPU_CONFIG ? resolve(ROOT, process.env.SOVITSKIT_DEMO_IGPU_CONFIG) : null,
    resolve(ROOT, 'sovitskit.igpu.local.json'),
    primaryNative,
    fallbackNative,
    resolve(ROOT, '.sovitskit/igpu-verify/config-igpu-bf16.json'),
  ].filter(Boolean);
  return candidates.find(p => existsSync(p)) || null;
}

async function inspectLiveCapabilities() {
  const configPath = resolveLiveConfigPath();
  const igpuConfigPath = resolveIgpuConfigPath('bf16');
  const hasDist = existsSync(resolve(ROOT, 'dist/index.js'));
  let hasTrtGpt = false;
  let hasTrtSovits = false;
  let hasIgpuNative = false;

  if (configPath) {
    try {
      const raw = JSON.parse((await readFile(configPath, 'utf8')).replace(/^\uFEFF/, ''));
      const base = dirname(configPath);
      if (typeof raw?.trtGptDirectory === 'string') {
        const dir = resolve(base, raw.trtGptDirectory);
        hasTrtGpt = existsSync(resolve(dir, 'manifest.json')) && existsSync(resolve(dir, 'transformer.plan'));
      }
      if (typeof raw?.trtSovitsDirectory === 'string') {
        const dir = resolve(base, raw.trtSovitsDirectory);
        hasTrtSovits = existsSync(resolve(dir, 'manifest.json'))
          && existsSync(resolve(dir, 'encoder.plan'))
          && existsSync(resolve(dir, 'flow_decoder.plan'));
      }
    } catch {
      // Ignore invalid local config during status polling; startLiveSession reports details.
    }
  }

  if (igpuConfigPath) {
    try {
      const raw = JSON.parse((await readFile(igpuConfigPath, 'utf8')).replace(/^\uFEFF/, ''));
      const base = dirname(igpuConfigPath);
      if (raw?.acceleration === 'ggml-ov-native' && typeof raw?.python === 'string' && typeof raw?.ovFrontendDirectory === 'string') {
        const pyPath = resolve(base, raw.python);
        const feDir = resolve(base, raw.ovFrontendDirectory);
        hasIgpuNative = existsSync(pyPath) && existsSync(resolve(feDir, 'bert_22l.xml'));
      }
    } catch {
      // Ignore invalid config during polling.
    }
  }

  const defaultMode = hasIgpuNative
    ? 'igpu_native_bf16'
    : (hasTrtGpt && hasTrtSovits ? 'tier_a' : 'sovitskit_cpu');
  const defaultOvThreads = CPU_CORES >= 8 ? 8 : Math.max(1, Math.min(4, CPU_CORES || 4));

  return {
    ready: Boolean(hasDist && (configPath || igpuConfigPath)),
    hasConfig: Boolean(configPath),
    hasIgpuConfig: Boolean(igpuConfigPath),
    hasIgpuNative,
    hasDist,
    hasTrtGpt,
    hasTrtSovits,
    defaultMode,
    defaultOvThreads,
  };
}

function isLoopbackRequest(req) {
  const port = req.socket.localPort;
  const hosts = ['127.0.0.1', 'localhost', '[::1]'].map(name => (port === 80 ? name : `${name}:${port}`));
  const authority = req.headers.host?.toLowerCase();
  const origin = req.headers.origin;
  if (!authority || !hosts.includes(authority)) return false;
  if (origin !== undefined && origin !== `http://${authority}`) return false;
  return true;
}

const CPU_MODEL = os.cpus()?.[0]?.model?.trim() || 'Unknown CPU';
const CPU_CORES = os.cpus()?.length || 0;

let liveSession = null;
let liveMode = null;
let liveGptPrefillDevice = null;
let liveOvThreads = null;
let liveStarting = false;
let liveBusy = false;
let liveActiveDone = null;
let liveInfo = null;
let idleGpuBeforeStart = null;

const isZeroDgpuMode = mode => mode === 'sovitskit_cpu' || mode === 'igpu_native_bf16' || mode === 'igpu_native_f32';

async function queryGpu() {
  try {
    const { stdout } = await execFileAsync('nvidia-smi', [
      '--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw',
      '--format=csv,noheader,nounits',
    ], { timeout: 2500 });
    const line = stdout.trim().split(/\r?\n/)[0] || '';
    const [name, used, total, util, temp, power] = line.split(',').map(s => s.trim());
    return {
      available: true,
      name,
      usedMiB: Number(used),
      totalMiB: Number(total),
      utilPct: Number(util),
      tempC: Number(temp),
      powerW: Number(power),
      ts: Date.now(),
    };
  } catch (err) {
    return { available: false, error: String(err?.message || err), ts: Date.now() };
  }
}

function sendJson(res, status, data) {
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
  });
  res.end(JSON.stringify(data));
}

async function readJsonBody(req) {
  const chunks = [];
  let len = 0;
  for await (const c of req) {
    len += c.length;
    if (len > 128 * 1024) throw new Error('Body too large');
    chunks.push(c);
  }
  if (!chunks.length) return {};
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

async function stopLiveSession() {
  if (!liveSession) return;
  const s = liveSession;
  liveSession = null;
  liveMode = null;
  liveGptPrefillDevice = null;
  liveOvThreads = null;
  liveInfo = null;
  liveBusy = false;
  liveActiveDone = null;
  try {
    await s.close();
  } catch {
    // ignore close errors
  }
}

async function startLiveSession(mode, opts = {}) {
  if (liveStarting) throw new Error('Session is currently starting');
  const isIgpuMode = mode === 'igpu_native_bf16' || mode === 'igpu_native_f32';
  const defaultOvThreads = CPU_CORES >= 8 ? 8 : Math.max(1, Math.min(4, CPU_CORES || 4));
  let requestedPrefill = null;
  let requestedOvThreads = null;
  if (isIgpuMode) {
    requestedPrefill = opts.gptPrefillDevice === undefined ? 'igpu' : String(opts.gptPrefillDevice);
    if (requestedPrefill !== 'igpu' && requestedPrefill !== 'cpu') {
      throw new Error('gptPrefillDevice 仅支持 igpu 或 cpu');
    }
    requestedOvThreads = opts.ovThreads === undefined ? defaultOvThreads : Number(opts.ovThreads);
    if (!Number.isInteger(requestedOvThreads) || requestedOvThreads < 1 || requestedOvThreads > 64) {
      throw new Error('ovThreads 必须为 1..64 的整数');
    }
  }
  const sameIgpuOpts = !isIgpuMode || (liveGptPrefillDevice === requestedPrefill && liveOvThreads === requestedOvThreads);
  if (liveSession && liveMode === mode && sameIgpuOpts && liveSession.status === 'ready') {
    const supHealth = typeof liveSession.healthInfo === 'function' ? liveSession.healthInfo() : null;
    return {
      mode: liveMode,
      gptPrefillDevice: liveGptPrefillDevice,
      ovThreads: liveOvThreads,
      runtimeInfo: { ...liveInfo, ...(liveSession.runtimeInfo || {}) },
      supervised: Boolean(supHealth),
      health: supHealth,
      idleGpuBeforeStart,
      loadedDeltaMiB: isZeroDgpuMode(mode) ? 0 : null,
    };
  }
  await stopLiveSession();
  const distIndex = resolve(ROOT, 'dist/index.js');
  if (!existsSync(distIndex)) {
    throw new Error('请先执行 npm run build 编译 dist/index.js');
  }

  const configPath = isIgpuMode
    ? resolveIgpuConfigPath(mode === 'igpu_native_f32' ? 'f32' : 'bf16')
    : resolveLiveConfigPath();
  if (!configPath) {
    throw new Error(isIgpuMode
      ? '未找到本地核显配置文件（sovitskit.igpu.local.json 或 .sovitskit/igpu-verify-native/config-native-bf16.json）'
      : '未找到本地配置文件，请设置 SOVITSKIT_DEMO_CONFIG 或运行 npx sovitskit init');
  }

  liveStarting = true;
  try {
    const gpuBefore = await queryGpu();
    idleGpuBeforeStart = gpuBefore.available ? gpuBefore.usedMiB : null;
    const { Session, SupervisedSession, loadConfig } = await import(`file://${distIndex.replace(/\\/g, '/')}`);
    const cfg = await loadConfig(configPath);
    let session;
    const t0 = performance.now();

    if (isIgpuMode) {
      cfg.device = 'igpu';
      cfg.ovSovitsPrecision = mode === 'igpu_native_f32' ? 'f32' : 'bf16';
      cfg.gptPrefillDevice = requestedPrefill;
      cfg.ovThreads = requestedOvThreads;
      session = await SupervisedSession.start(cfg, {
        warmupOnStart: true,
        warmupText: '你好。',
        warmupLanguage: 'zh',
        backoffMs: [500, 1000, 2000],
      });
    } else if (mode === 'tier_a') {
      if (!cfg.trtGptDirectory || !cfg.trtSovitsDirectory) {
        throw new Error('GPU 档位 A 需要已配置的 trtGptDirectory 与 trtSovitsDirectory（请先运行 npx sovitskit prepare-trt-gpt 与 prepare-trt-sovits，或切换为核显原生 / 纯 CPU / 普通 CUDA 模式）');
      }
      cfg.device = 'cuda';
      cfg.g2pwDevice = 'cpu';
      cfg.bertDevice = 'cuda';
      cfg.acceleration = 'trt-gpt-sovits';
      session = await Session.start(cfg);
    } else if (mode === 'tier_b') {
      if (!cfg.trtGptDirectory || !cfg.trtSovitsDirectory) {
        throw new Error('GPU 档位 B 需要已配置的 trtGptDirectory 与 trtSovitsDirectory（请先运行 npx sovitskit prepare-trt-gpt 与 prepare-trt-sovits，或切换为核显原生 / 纯 CPU / 普通 CUDA 模式）');
      }
      cfg.device = 'cuda';
      cfg.g2pwDevice = 'cpu';
      cfg.bertDevice = 'cpu';
      cfg.bertCpuDtype = 'bf16';
      cfg.acceleration = 'trt-gpt-sovits';
      session = await Session.start(cfg);
    } else if (mode === 'sovitskit_cpu') {
      cfg.device = 'cpu';
      cfg.acceleration = 'none';
      cfg.g2pwDevice = 'cpu';
      cfg.bertDevice = 'cpu';
      cfg.bertCpuDtype = 'bf16';
      cfg.cacheSpeaker = true;
      delete cfg.trtGptDirectory;
      delete cfg.trtSovitsDirectory;
      session = await Session.start(cfg);
    } else if (mode === 'plain_cuda' || mode === 'official_cuda') {
      mode = 'plain_cuda';
      cfg.device = 'cuda';
      cfg.g2pwDevice = 'cuda';
      cfg.bertDevice = 'cuda';
      cfg.acceleration = 'none';
      delete cfg.trtGptDirectory;
      delete cfg.trtSovitsDirectory;
      session = await Session.start(cfg);
    } else {
      throw new Error('Unsupported mode: ' + mode);
    }

    const startupMs = performance.now() - t0;
    liveSession = session;
    liveMode = mode;
    liveGptPrefillDevice = isIgpuMode ? requestedPrefill : null;
    liveOvThreads = isIgpuMode ? requestedOvThreads : null;
    liveInfo = { ...session.runtimeInfo, startupMs };
    const supHealth = typeof session.healthInfo === 'function' ? session.healthInfo() : null;
    const gpuAfter = await queryGpu();
    return {
      mode: liveMode,
      gptPrefillDevice: liveGptPrefillDevice,
      ovThreads: liveOvThreads,
      startupMs,
      supervised: Boolean(supHealth),
      health: supHealth,
      runtimeInfo: liveInfo,
      idleGpuBeforeStart,
      loadedGpuMiB: gpuAfter.available ? gpuAfter.usedMiB : null,
      loadedDeltaMiB: isZeroDgpuMode(mode)
        ? 0
        : (gpuAfter.available && idleGpuBeforeStart != null ? gpuAfter.usedMiB - idleGpuBeforeStart : null),
    };
  } finally {
    liveStarting = false;
  }
}

const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url || '/', `http://${HOST}:${PORT}`);
    const pathname = url.pathname;

    if (req.method === 'GET' && (pathname === '/' || pathname === '/index.html')) {
      const html = await readFile(resolve(__dirname, 'index.html'), 'utf8');
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' });
      res.end(html);
      return;
    }

    if (req.method === 'GET' && pathname === '/data.json') {
      const data = await readFile(resolve(__dirname, 'data.json'), 'utf8');
      res.writeHead(200, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' });
      res.end(data);
      return;
    }

    if (req.method === 'POST' && !isLoopbackRequest(req)) {
      sendJson(res, 403, { error: 'Local loopback requests only' });
      return;
    }

    if (req.method === 'GET' && pathname === '/api/gpu') {
      const [gpu, liveCapabilities] = await Promise.all([queryGpu(), inspectLiveCapabilities()]);
      const supHealth = liveSession && typeof liveSession.healthInfo === 'function' ? liveSession.healthInfo() : null;
      const curInfo = liveSession?.runtimeInfo || liveInfo || {};
      const status = liveStarting
        ? 'starting'
        : (supHealth ? supHealth.status : (liveSession ? liveSession.status : 'idle'));
      const zeroDgpu = isZeroDgpuMode(liveMode);
      sendJson(res, 200, {
        ...gpu,
        host: {
          cpuModel: CPU_MODEL,
          cpuCores: CPU_CORES,
          totalMemGiB: Number((os.totalmem() / (1024 ** 3)).toFixed(1)),
        },
        live: {
          active: Boolean(liveSession && status === 'ready'),
          loaded: Boolean(liveSession),
          status,
          starting: liveStarting,
          busy: liveBusy,
          mode: liveMode,
          supervised: Boolean(supHealth),
          igpuDevice: typeof curInfo.igpuDevice === 'string' ? curInfo.igpuDevice : null,
          gptPrefillDevice: typeof curInfo.gptPrefillDevice === 'string' ? curInfo.gptPrefillDevice : liveGptPrefillDevice,
          ovThreads: typeof curInfo.ovThreads === 'number' ? curInfo.ovThreads : liveOvThreads,
          zeroTorch: Boolean(curInfo.zeroTorch),
          rssMiB: typeof curInfo.rssMiB === 'number' && Number.isFinite(curInfo.rssMiB) ? Number(curInfo.rssMiB.toFixed(1)) : null,
          restartCount: supHealth ? supHealth.restartCount : 0,
          uptimeSeconds: supHealth ? supHealth.uptimeSeconds : 0,
          lastRestartReason: supHealth ? supHealth.lastRestartReason : null,
          idleGpuBeforeStart,
          deltaMiB: zeroDgpu
            ? 0
            : (gpu.available && idleGpuBeforeStart != null && liveSession ? gpu.usedMiB - idleGpuBeforeStart : null),
        },
        audioAvailable: Object.fromEntries(Object.entries(AUDIO_FILES).map(([k, p]) => [k, existsSync(p)])),
        liveCapable: liveCapabilities.ready,
        liveCapabilities,
      });
      return;
    }

    if (req.method === 'GET' && pathname.startsWith('/api/audio/')) {
      const key = pathname.slice('/api/audio/'.length);
      const filePath = AUDIO_FILES[key];
      if (!filePath || !existsSync(filePath)) {
        sendJson(res, 404, { error: 'Audio sample not found: ' + key });
        return;
      }
      const info = await stat(filePath);
      const buf = await readFile(filePath);
      res.writeHead(200, {
        'content-type': 'audio/wav',
        'content-length': String(info.size),
        'cache-control': 'no-store',
      });
      res.end(buf);
      return;
    }

    if (req.method === 'POST' && pathname === '/api/live/start') {
      const body = await readJsonBody(req);
      const caps = await inspectLiveCapabilities();
      const mode = String(body.mode || caps.defaultMode || 'tier_a');
      const result = await startLiveSession(mode, {
        gptPrefillDevice: body.gptPrefillDevice,
        ovThreads: body.ovThreads,
      });
      sendJson(res, 200, result);
      return;
    }

    if (req.method === 'POST' && pathname === '/api/live/stop') {
      await stopLiveSession();
      const gpu = await queryGpu();
      sendJson(res, 200, { stopped: true, gpu });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/live/cancel') {
      const cancelled = liveSession ? await liveSession.cancel() : false;
      sendJson(res, 200, { cancelled });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/live/fault') {
      if (!liveSession || typeof liveSession.healthInfo !== 'function' || !isZeroDgpuMode(liveMode) || liveMode === 'sovitskit_cpu') {
        sendJson(res, 400, { error: '仅在核显原生守护模式（igpu_native_*）运行中支持模拟崩溃自愈' });
        return;
      }
      if (liveSession.status !== 'ready') {
        sendJson(res, 409, { error: `当前守护状态为 ${liveSession.status}，请等待恢复完成后再试` });
        return;
      }
      const pid = liveSession.runtimeInfo?.pid;
      if (!Number.isInteger(pid) || pid <= 0 || pid === process.pid) {
        sendJson(res, 500, { error: '无法获取当前受管 worker 进程 PID' });
        return;
      }
      try {
        process.kill(pid);
      } catch (err) {
        sendJson(res, 500, { error: `注入故障失败: ${err?.message || err}` });
        return;
      }
      await new Promise(r => setTimeout(r, 80));
      sendJson(res, 200, {
        faulted: true,
        killedPid: pid,
        status: liveSession.status,
        health: liveSession.healthInfo(),
      });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/live/synthesize') {
      const body = await readJsonBody(req);
      const text = String(body.text || '').trim();
      if (!text) {
        sendJson(res, 400, { error: '文本不能为空' });
        return;
      }
      if (!liveSession || liveSession.status !== 'ready') {
        sendJson(res, 400, { error: liveSession ? `引擎当前状态为 ${liveSession.status}，请稍候` : '请先加载一个引擎档位' });
        return;
      }
      if (liveBusy) {
        if (!body.preempt) {
          sendJson(res, 409, { error: '当前引擎正忙，请稍候或勾选「抢占打断」/ 先点击取消' });
          return;
        }
        await liveSession.cancel().catch(() => {});
        if (liveActiveDone) await liveActiveDone;
        if (!liveSession || liveSession.status !== 'ready') {
          sendJson(res, 503, { error: '引擎不可用' });
          return;
        }
        if (liveBusy) {
          sendJson(res, 409, { error: '已有新的抢占请求正在执行' });
          return;
        }
      }

      liveBusy = true;
      let resolveActiveDone;
      liveActiveDone = new Promise(r => { resolveActiveDone = r; });

      res.writeHead(200, {
        'content-type': 'application/x-ndjson; charset=utf-8',
        'cache-control': 'no-store',
        'x-accel-buffering': 'no',
      });
      const activeSession = liveSession;
      const activeMode = liveMode;
      const stream = activeSession.synthesizeStream({
        text,
        language: 'zh',
        seed: Number.isInteger(body.seed) ? body.seed : 9001,
        topK: 5,
        topP: 0.8,
        temperature: 0.7,
        streaming: true,
      });
      const t0 = performance.now();
      let chunkIdx = 0;
      const onClose = () => {
        if (!res.writableEnded) void activeSession?.cancel();
      };
      res.once('close', onClose);
      try {
        for await (const chunk of stream) {
          chunkIdx += 1;
          const elapsedMs = performance.now() - t0;
          res.write(JSON.stringify({
            type: 'chunk',
            index: chunkIdx,
            atMs: Number(elapsedMs.toFixed(2)),
            sampleRate: chunk.sampleRate,
            bytes: chunk.pcm.length,
            pcmBase64: chunk.pcm.toString('base64'),
          }) + '\n');
        }
        const metrics = await stream.completed;
        if (liveInfo && typeof metrics.rssMiB === 'number') {
          liveInfo = { ...liveInfo, rssMiB: metrics.rssMiB };
        }
        const gpu = await queryGpu();
        const zeroDgpu = isZeroDgpuMode(activeMode);
        res.write(JSON.stringify({
          type: 'done',
          mode: activeMode,
          metrics,
          gpu,
          deltaMiB: zeroDgpu
            ? 0
            : (gpu.available && idleGpuBeforeStart != null ? gpu.usedMiB - idleGpuBeforeStart : null),
          rssMiB: metrics.rssMiB ?? activeSession.runtimeInfo?.rssMiB ?? null,
          zeroTorch: Boolean(metrics.zeroTorch ?? activeSession.runtimeInfo?.zeroTorch),
        }) + '\n');
      } catch (err) {
        res.write(JSON.stringify({
          type: 'error',
          cancelled: err?.name === 'AbortError',
          message: String(err?.message || err),
        }) + '\n');
      } finally {
        res.off('close', onClose);
        liveBusy = false;
        resolveActiveDone();
        res.end();
      }
      return;
    }

    sendJson(res, 404, { error: 'Not found' });
  } catch (err) {
    if (!res.headersSent) {
      sendJson(res, 500, { error: String(err?.message || err) });
    } else {
      res.end();
    }
  }
});

const shutdown = async () => {
  await stopLiveSession();
  server.close(() => process.exit(0));
};
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

server.listen(PORT, HOST, async () => {
  const addr = server.address();
  const actualPort = typeof addr === 'object' && addr ? addr.port : PORT;
  const caps = await inspectLiveCapabilities();
  const wavCount = Object.values(AUDIO_FILES).filter(p => existsSync(p)).length;
  console.log(`SovitsKit Open-Source Benchmark & Live Demo running at http://${HOST}:${actualPort}`);
  console.log(`Status: benchmark snapshot ready | local sample WAVs: ${wavCount}/${Object.keys(AUDIO_FILES).length} | live lab: ${caps.ready ? `ready (default: ${caps.defaultMode})` : 'setup required (run npm run build & npx sovitskit init)'}`);
  console.log('Press Ctrl+C to stop (releases any loaded worker automatically).');
});
