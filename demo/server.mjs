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
};

function resolveLiveConfigPath() {
  const candidates = [
    process.env.SOVITSKIT_DEMO_CONFIG ? resolve(ROOT, process.env.SOVITSKIT_DEMO_CONFIG) : null,
    resolve(ROOT, 'sovitskit.local.json'),
  ].filter(Boolean);
  return candidates.find(p => existsSync(p)) || null;
}

async function inspectLiveCapabilities() {
  const configPath = resolveLiveConfigPath();
  const hasDist = existsSync(resolve(ROOT, 'dist/index.js'));
  let hasTrtGpt = false;
  let hasTrtSovits = false;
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
  return {
    ready: Boolean(configPath && hasDist),
    hasConfig: Boolean(configPath),
    hasDist,
    hasTrtGpt,
    hasTrtSovits,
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
let liveStarting = false;
let liveBusy = false;
let liveInfo = null;
let idleGpuBeforeStart = null;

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
  liveInfo = null;
  liveBusy = false;
  try {
    await s.close();
  } catch {
    // ignore close errors
  }
}

async function startLiveSession(mode) {
  if (liveStarting) throw new Error('Session is currently starting');
  if (liveSession && liveMode === mode && liveSession.status === 'ready') {
    return { mode: liveMode, runtimeInfo: liveInfo, idleGpuBeforeStart };
  }
  await stopLiveSession();
  const configPath = resolveLiveConfigPath();
  if (!configPath) {
    throw new Error('未找到本地配置文件，请设置 SOVITSKIT_DEMO_CONFIG 或运行 npx sovitskit init');
  }
  const distIndex = resolve(ROOT, 'dist/index.js');
  if (!existsSync(distIndex)) {
    throw new Error('请先执行 npm run build 编译 dist/index.js');
  }
  liveStarting = true;
  try {
    const gpuBefore = await queryGpu();
    idleGpuBeforeStart = gpuBefore.available ? gpuBefore.usedMiB : null;
    const { Session, loadConfig } = await import(`file://${distIndex.replace(/\\/g, '/')}`);
    const cfg = await loadConfig(configPath);
    if (mode === 'tier_a') {
      if (!cfg.trtGptDirectory || !cfg.trtSovitsDirectory) {
        throw new Error('GPU 档位 A 需要已配置的 trtGptDirectory 与 trtSovitsDirectory（请先运行 npx sovitskit prepare-trt-gpt 与 prepare-trt-sovits，或切换为纯 CPU / 普通 CUDA（关闭 TRT）模式）');
      }
      cfg.device = 'cuda';
      cfg.g2pwDevice = 'cpu';
      cfg.bertDevice = 'cuda';
      cfg.acceleration = 'trt-gpt-sovits';
    } else if (mode === 'tier_b') {
      if (!cfg.trtGptDirectory || !cfg.trtSovitsDirectory) {
        throw new Error('GPU 档位 B 需要已配置的 trtGptDirectory 与 trtSovitsDirectory（请先运行 npx sovitskit prepare-trt-gpt 与 prepare-trt-sovits，或切换为纯 CPU / 普通 CUDA（关闭 TRT）模式）');
      }
      cfg.device = 'cuda';
      cfg.g2pwDevice = 'cpu';
      cfg.bertDevice = 'cpu';
      cfg.bertCpuDtype = 'bf16';
      cfg.acceleration = 'trt-gpt-sovits';
    } else if (mode === 'sovitskit_cpu') {
      cfg.device = 'cpu';
      cfg.acceleration = 'none';
      cfg.g2pwDevice = 'cpu';
      cfg.bertDevice = 'cpu';
      cfg.bertCpuDtype = 'bf16';
      cfg.cacheSpeaker = true;
      delete cfg.trtGptDirectory;
      delete cfg.trtSovitsDirectory;
    } else if (mode === 'plain_cuda' || mode === 'official_cuda') {
      mode = 'plain_cuda';
      cfg.device = 'cuda';
      cfg.g2pwDevice = 'cuda';
      cfg.bertDevice = 'cuda';
      cfg.acceleration = 'none';
      delete cfg.trtGptDirectory;
      delete cfg.trtSovitsDirectory;
    } else {
      throw new Error('Unsupported mode: ' + mode);
    }
    const t0 = performance.now();
    const session = await Session.start(cfg);
    const startupMs = performance.now() - t0;
    liveSession = session;
    liveMode = mode;
    liveInfo = { ...session.runtimeInfo, startupMs };
    const gpuAfter = await queryGpu();
    return {
      mode: liveMode,
      startupMs,
      runtimeInfo: liveInfo,
      idleGpuBeforeStart,
      loadedGpuMiB: gpuAfter.available ? gpuAfter.usedMiB : null,
      loadedDeltaMiB: (gpuAfter.available && idleGpuBeforeStart != null && mode !== 'sovitskit_cpu')
        ? gpuAfter.usedMiB - idleGpuBeforeStart
        : (mode === 'sovitskit_cpu' ? 0 : null),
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
      const isCpuLive = liveMode === 'sovitskit_cpu';
      sendJson(res, 200, {
        ...gpu,
        host: {
          cpuModel: CPU_MODEL,
          cpuCores: CPU_CORES,
          totalMemGiB: Number((os.totalmem() / (1024 ** 3)).toFixed(1)),
        },
        live: {
          active: !!liveSession && liveSession.status === 'ready',
          starting: liveStarting,
          busy: liveBusy,
          mode: liveMode,
          idleGpuBeforeStart,
          deltaMiB: isCpuLive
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
      const mode = String(body.mode || 'tier_a');
      const result = await startLiveSession(mode);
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

    if (req.method === 'POST' && pathname === '/api/live/synthesize') {
      if (!liveSession || liveSession.status !== 'ready') {
        sendJson(res, 400, { error: '请先加载一个引擎档位' });
        return;
      }
      if (liveBusy) {
        sendJson(res, 409, { error: '当前引擎正忙，请稍候或先点击取消' });
        return;
      }
      const body = await readJsonBody(req);
      const text = String(body.text || '').trim();
      if (!text) {
        sendJson(res, 400, { error: '文本不能为空' });
        return;
      }
      liveBusy = true;
      res.writeHead(200, {
        'content-type': 'application/x-ndjson; charset=utf-8',
        'cache-control': 'no-store',
        'x-accel-buffering': 'no',
      });
      const stream = liveSession.synthesizeStream({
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
        if (!res.writableEnded) void liveSession?.cancel();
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
        const gpu = await queryGpu();
        res.write(JSON.stringify({
          type: 'done',
          mode: liveMode,
          metrics,
          gpu,
          deltaMiB: liveMode === 'sovitskit_cpu'
            ? 0
            : (gpu.available && idleGpuBeforeStart != null ? gpu.usedMiB - idleGpuBeforeStart : null),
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

server.listen(PORT, HOST, () => {
  const addr = server.address();
  const actualPort = typeof addr === 'object' && addr ? addr.port : PORT;
  const hasConfig = Boolean(resolveLiveConfigPath());
  const hasDist = existsSync(resolve(ROOT, 'dist/index.js'));
  const wavCount = Object.values(AUDIO_FILES).filter(p => existsSync(p)).length;
  console.log(`SovitsKit Open-Source Benchmark & Live Demo running at http://${HOST}:${actualPort}`);
  console.log(`Status: benchmark snapshot ready | local sample WAVs: ${wavCount}/${Object.keys(AUDIO_FILES).length} | live lab: ${hasConfig && hasDist ? 'ready' : 'setup required (run npm run build & npx sovitskit init)'}`);
  console.log('Press Ctrl+C to stop (releases any loaded worker automatically).');
});
