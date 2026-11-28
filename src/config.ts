import { readFile, access, mkdir, writeFile, appendFile, lstat } from 'node:fs/promises';
import { isAbsolute, resolve, relative, dirname } from 'node:path';

/** Keep the configured interpreter independent of caller Python installations. */
export function pythonEnvironment(overrides: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const inherited=Object.fromEntries(Object.entries(process.env).filter(([key])=>
    /^(?:PATH|PATHEXT|SystemRoot|WINDIR|COMSPEC|TEMP|TMP|USERPROFILE|HOME|APPDATA|LOCALAPPDATA|ProgramData|ProgramFiles(?:\(x86\))?|LANG|LC_ALL|NUMBER_OF_PROCESSORS|PROCESSOR_ARCHITECTURE|PROCESSOR_ARCHITEW6432)$/i.test(key)
    || /^(?:SOVITSKIT_|CUDA_|CUDNN_|CUBLAS_|NVIDIA_TF32_|PYTORCH_|OMP_|MKL_|NUMBA_|KMP_)/i.test(key)));
  return {...inherited,...overrides,PYTHONNOUSERSITE:'1',HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'};
}

export const UPSTREAM_COMMIT = 'e91506f1fba265e1841617c3042a1573206a7351';
export interface Config {
  schemaVersion: 1;
  backend: 'python';
  device: 'cpu' | 'cuda';
  acceleration?: 'none' | 'cuda-graph' | 'trt-speaker' | 'trt-gpt' | 'trt-gpt-sovits';
  trtGptDirectory?: string;
  trtSovitsDirectory?: string;
  trtSpeakerEngine?: string;
  cacheSpeaker?: boolean;
  referenceFeaturesDirectory?: string;
  retainCudaCache?: boolean;
  trtCudaGraph?: boolean;
  g2pwDevice?: 'cpu' | 'cuda';
  bertDevice?: 'cpu' | 'cuda';
  bertCpuDtype?: 'bf16' | 'fp32';
  python: string;
  source: string;
  stateDir: string;
  models: { gpt: string; sovits: string; bert: string; hubert: string };
  reference: { audio: string; text: string; language: string };
  threads: number;
  timeoutMs: number;
}
const record = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x);
export function validateConfig(x: unknown): asserts x is Config {
  if (!record(x) || x.schemaVersion !== 1 || x.backend !== 'python') throw new Error('Expected schemaVersion=1 and backend=python; full native TensorRT backend is not implemented.');
  if (x.device !== 'cpu' && x.device !== 'cuda') throw new Error('device must be cpu or cuda');
  if(x.cacheSpeaker!==undefined && typeof x.cacheSpeaker!=='boolean') throw new Error('cacheSpeaker must be boolean');
  for(const k of ['retainCudaCache','trtCudaGraph']) if(x[k]!==undefined && typeof x[k]!=='boolean') throw new Error(`${k} must be boolean`);
  if (x.acceleration !== undefined && !['none','cuda-graph','trt-speaker','trt-gpt','trt-gpt-sovits'].includes(String(x.acceleration))) throw new Error('Unknown acceleration mode');
  if (x.acceleration && x.acceleration !== 'none' && x.device !== 'cuda') throw new Error(`${x.acceleration} requires device=cuda`);
  if((x.acceleration==='trt-gpt' || x.acceleration==='trt-gpt-sovits') && (typeof x.trtGptDirectory!=='string' || !isAbsolute(x.trtGptDirectory))) throw new Error('GPT TRT requires an absolute resolved trtGptDirectory path');
  if(x.acceleration==='trt-gpt-sovits' && (typeof x.trtSovitsDirectory!=='string' || !isAbsolute(x.trtSovitsDirectory))) throw new Error('SoVITS TRT requires an absolute resolved trtSovitsDirectory path');
  if(x.acceleration==='trt-speaker' && (typeof x.trtSpeakerEngine!=='string' || !isAbsolute(x.trtSpeakerEngine))) throw new Error('trt-speaker requires an absolute resolved trtSpeakerEngine path');
  if (x.g2pwDevice !== undefined && x.g2pwDevice !== 'cpu' && x.g2pwDevice !== 'cuda') throw new Error('g2pwDevice must be cpu or cuda');
  if (x.device === 'cpu' && x.g2pwDevice === 'cuda') throw new Error('CPU mode cannot use CUDA G2PW');
  if (x.bertDevice !== undefined && x.bertDevice !== 'cpu' && x.bertDevice !== 'cuda') throw new Error('bertDevice must be cpu or cuda');
  if (x.device === 'cpu' && x.bertDevice === 'cuda') throw new Error('CPU mode cannot use CUDA BERT');
  if (x.bertCpuDtype !== undefined && x.bertCpuDtype !== 'bf16' && x.bertCpuDtype !== 'fp32') throw new Error('bertCpuDtype must be bf16 or fp32');
  for (const key of ['python', 'source', 'stateDir']) if (typeof x[key] !== 'string' || !isAbsolute(x[key])) throw new Error(`${key} must be an absolute path`);
  if(x.referenceFeaturesDirectory!==undefined) {
    if(typeof x.referenceFeaturesDirectory!=='string'||!isAbsolute(x.referenceFeaturesDirectory)) throw new Error('referenceFeaturesDirectory must be an absolute resolved path');
    const cache=relative(resolve(String(x.stateDir),'cache'),x.referenceFeaturesDirectory);
    if(!cache||cache.startsWith('..')||isAbsolute(cache)) throw new Error('referenceFeaturesDirectory must be inside stateDir/cache');
  }
  const withinRuntime = relative(resolve(String(x.stateDir), 'runtimes'), String(x.source));
  if (!withinRuntime || withinRuntime.startsWith('..') || isAbsolute(withinRuntime)) throw new Error('source must be a dedicated copy inside stateDir/runtimes; run prepare-runtime.ps1');
  if (!record(x.models)) throw new Error('models is required');
  for (const key of ['gpt', 'sovits', 'bert', 'hubert']) if (typeof x.models[key] !== 'string' || !isAbsolute(x.models[key])) throw new Error(`models.${key} must be an absolute path`);
  if (!record(x.reference) || typeof x.reference.audio !== 'string' || !isAbsolute(x.reference.audio) || typeof x.reference.text !== 'string' || !x.reference.text.trim() || typeof x.reference.language !== 'string' || !x.reference.language) throw new Error('reference requires absolute audio path, text and language');
  if (!Number.isInteger(x.threads) || Number(x.threads) < 1 || Number(x.threads) > 64) throw new Error('threads must be an integer in 1..64');
  if (!Number.isInteger(x.timeoutMs) || Number(x.timeoutMs) < 1000) throw new Error('timeoutMs must be >= 1000');
}
export async function loadConfig(path: string): Promise<Config> {
  const c: unknown = JSON.parse((await readFile(path, 'utf8')).replace(/^\uFEFF/, ''));
  const base=dirname(resolve(path));
  if(record(c)) {
    for(const key of ['python','source','stateDir','trtSpeakerEngine','trtGptDirectory','trtSovitsDirectory','referenceFeaturesDirectory']) if(typeof c[key] === 'string') c[key]=resolve(base,c[key]);
    if(record(c.models)) for(const key of ['gpt','sovits','bert','hubert']) if(typeof c.models[key] === 'string') c.models[key]=resolve(base,c.models[key]);
    if(record(c.reference) && typeof c.reference.audio === 'string') c.reference.audio=resolve(base,c.reference.audio);
  }
  validateConfig(c); return c;
}
export async function doctor(c: Config) {
  const paths = { python: c.python, source: resolve(c.source, 'GPT_SoVITS/TTS_infer_pack/TTS.py'), license: resolve(c.source, 'LICENSE'), ...c.models, reference: c.reference.audio, g2pw: resolve(c.source, 'GPT_SoVITS/text/G2PWModel/g2pW.onnx'), languageDetector: resolve(c.source, 'GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin'), speaker: resolve(c.source, 'GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt') };
  const engines: Record<string,string>={};
  if(c.acceleration==='trt-speaker' && c.trtSpeakerEngine) engines.trtSpeakerEngine=c.trtSpeakerEngine;
  if((c.acceleration==='trt-gpt'||c.acceleration==='trt-gpt-sovits') && c.trtGptDirectory) {
    for(const name of ['manifest.json','transformer.plan'])
      engines[`gpt/${name}`]=resolve(c.trtGptDirectory,name);
  }
  if(c.acceleration==='trt-gpt-sovits' && c.trtSovitsDirectory) {
    for(const name of ['manifest.json','encoder.plan','flow_decoder.plan'])
      engines[`sovits/${name}`]=resolve(c.trtSovitsDirectory,name);
  }
  return Promise.all(Object.entries({...paths,...engines}).map(async ([name, path]) => { try { await access(path); return { name, path, exists: true }; } catch { return { name, path, exists: false }; } }));
}
export async function init(root: string) {
  const state = resolve(root, '.sovitskit');
  await Promise.all(['runtimes', 'models', 'engines', 'cache', 'outputs'].map(p => mkdir(resolve(state, p), { recursive: true })));
  const example: Config = { schemaVersion: 1, backend: 'python', device: 'cpu', cacheSpeaker: true, g2pwDevice: 'cpu', bertCpuDtype: 'bf16', python: resolve(state, 'runtimes/python/python.exe'), source: resolve(state, 'runtimes/gpt-sovits/source'), stateDir: state, models: { gpt: resolve(state, 'models/voice.ckpt'), sovits: resolve(state, 'models/voice.pth'), bert: resolve(state, 'models/chinese-roberta-wwm-ext-large'), hubert: resolve(state, 'models/chinese-hubert-base') }, reference: { audio: resolve(state, 'models/reference.wav'), text: '填写参考音频的逐字文本。', language: 'zh' }, threads: 4, timeoutMs: 600000 };
  const path = resolve(root, 'sovitskit.local.json');
  const portable=JSON.parse(JSON.stringify(example));
  for(const key of ['python','source','stateDir']) portable[key]=relative(root,portable[key]);
  for(const key of ['gpt','sovits','bert','hubert']) portable.models[key]=relative(root,portable.models[key]);
  portable.reference.audio=relative(root,portable.reference.audio);
  await writeFile(path, JSON.stringify(portable, null, 2) + '\n', { flag: 'wx' });
  const ignore=resolve(root,'.gitignore');
  const existing=await lstat(ignore).catch(e=>{if(e.code!=='ENOENT') throw e;return undefined;});
  if(existing && (!existing.isFile() || existing.isSymbolicLink())) throw new Error('Config created; .gitignore must be a regular file. Ignore /.sovitskit/ and /sovitskit.local.json before committing.');
  const rules=existing?await readFile(ignore,'utf8'):'';
  const lines=rules.split(/\r?\n/),missing=['/.sovitskit/','/sovitskit.local.json'].filter(rule=>!lines.includes(rule));
  if(missing.length) await appendFile(ignore,(rules && !rules.endsWith('\n')?'\n':'')+'# SovitsKit private local state\n'+missing.join('\n')+'\n');
  return path;
}
