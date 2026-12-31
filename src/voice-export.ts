import childProcess from 'node:child_process';
import { once } from 'node:events';
import { lstat, mkdir, mkdtemp, readFile, rename, rm, stat } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { doctor, pythonEnvironment, type Config } from './config.js';

// Preparation may use a separate, trusted training checkout outside stateDir/runtimes.
// Read only the local inputs needed for extraction, never the service state or bindings.
async function preparationInputs(configPath: string) {
  const raw = JSON.parse((await readFile(configPath, 'utf8')).replace(/^\uFEFF/, ''));
  if (raw?.schemaVersion !== 1 || raw.backend !== 'python') {
    throw new Error('Expected a schemaVersion=1 Python preparation config');
  }
  if (!Number.isInteger(raw.threads) || raw.threads < 1 || raw.threads > 64) {
    throw new Error('threads must be an integer in 1..64');
  }
  if (!Number.isInteger(raw.timeoutMs) || raw.timeoutMs < 1000) {
    throw new Error('timeoutMs must be an integer >= 1000');
  }
  const base = dirname(resolve(configPath));
  function path(value: unknown, name: string) {
    if (typeof value !== 'string' || !value.trim()) throw new Error(`Preparation config requires ${name}`);
    return resolve(base, value);
  }
  return {
    schemaVersion: 1, backend: 'python', device: 'cpu',
    python: path(raw.python, 'python'), source: path(raw.source, 'source'),
    threads: raw.threads, timeoutMs: raw.timeoutMs,
    models: {
      gpt: path(raw.models?.gpt, 'models.gpt'), sovits: path(raw.models?.sovits, 'models.sovits'),
      bert: path(raw.models?.bert, 'models.bert'), hubert: path(raw.models?.hubert, 'models.hubert'),
    },
  } satisfies Omit<Config, 'stateDir'>;
}

export async function exportVoiceReference(
  configPath: string, audio: string, text: string, language: string, destination: string,
): Promise<void> {
  if (!text.trim()) throw new Error('Reference text must not be empty');
  if (!['auto', 'auto_yue', 'en', 'zh', 'ja', 'yue', 'ko', 'all_zh', 'all_ja', 'all_yue', 'all_ko'].includes(language)) {
    throw new Error('Unsupported reference language');
  }
  if (!destination.trim()) throw new Error('Reference output directory is required');
  const out = resolve(destination);
  const existing = await lstat(out).catch(error => {
    if (error.code !== 'ENOENT') throw error;
    return undefined;
  });
  if (existing) throw new Error('Refusing existing reference output: ' + out);
  if (!/\.wav$/i.test(audio) || !(await stat(audio)).isFile()) throw new Error('Expected a reference WAV file');

  const inputs = await preparationInputs(configPath);
  const reference = { audio: resolve(audio), text: text.trim(), language };
  await mkdir(dirname(out), { recursive: true });
  const stateDir = await mkdtemp(join(dirname(out), '.voice-export-'));
  try {
    const config = { ...inputs, reference, stateDir };
    const missing = (await doctor(config)).filter(asset => !asset.exists);
    if (missing.length) throw new Error('Missing local preparation assets: ' + missing.map(asset => asset.name).join(', '));

    const env = pythonEnvironment({
      CUDA_VISIBLE_DEVICES: '', PYTHONUTF8: '1', HF_HUB_DISABLE_TELEMETRY: '1',
      TEMP: stateDir, TMP: stateDir, HF_HOME: join(stateDir, 'hf'), TORCH_HOME: join(stateDir, 'torch'),
      NUMBA_CACHE_DIR: join(stateDir, 'numba'), TORCH_FORCE_WEIGHTS_ONLY_LOAD: '1',
      OMP_NUM_THREADS: String(inputs.threads), MKL_NUM_THREADS: String(inputs.threads),
    });
    for (const key of Object.keys(env)) {
      if (/^SOVITSKIT_/i.test(key)) delete env[key];
    }
    const helper = fileURLToPath(new URL('../python/export_voice_reference.py', import.meta.url));
    const child = childProcess.spawn(inputs.python, ['-B', '-u', helper], {
      cwd: inputs.source, env, timeout: inputs.timeoutMs, windowsHide: true, stdio: ['pipe', 2, 2],
    });
    const closed = once(child, 'close');
    let inputError: Error | undefined;
    child.stdin!.once('error', error => { inputError = error; });
    child.stdin!.end(JSON.stringify(config) + '\n');
    const [code, signal] = await closed;
    if (inputError) throw inputError;
    if (code !== 0) throw new Error(`Reference export failed (${signal ?? code})`);
    await rename(join(stateDir, 'reference'), out);
  } finally {
    await rm(stateDir, { recursive: true, force: true });
  }
}
