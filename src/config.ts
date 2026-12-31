import { readFile, access, mkdir, writeFile, appendFile, lstat, stat } from 'node:fs/promises';
import { isAbsolute, resolve, relative, dirname } from 'node:path';

/** Keep the configured interpreter independent of caller Python installations. */
export function pythonEnvironment(overrides: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const inherited=Object.fromEntries(Object.entries(process.env).filter(([key])=>
    /^(?:PATH|PATHEXT|SystemRoot|WINDIR|COMSPEC|TEMP|TMP|USERPROFILE|HOME|APPDATA|LOCALAPPDATA|ProgramData|ProgramFiles(?:\(x86\))?|LANG|LC_ALL|NUMBER_OF_PROCESSORS|PROCESSOR_ARCHITECTURE|PROCESSOR_ARCHITEW6432)$/i.test(key)
    || /^(?:SOVITSKIT_|CUDA_|CUDNN_|CUBLAS_|NVIDIA_TF32_|PYTORCH_|OMP_|MKL_|NUMBA_|KMP_)/i.test(key)));
  return {...inherited,...overrides,PYTHONNOUSERSITE:'1',HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'};
}

export const UPSTREAM_COMMIT = 'e91506f1fba265e1841617c3042a1573206a7351';
export type AccelerationMode =
  | 'none'
  | 'cuda-graph'
  | 'trt-speaker'
  | 'trt-gpt'
  | 'trt-gpt-sovits'
  | 'ggml-ov'
  | 'ggml-ov-native'
  | 'ov-cpu';
export interface Config {
  schemaVersion: 1;
  backend: 'python';
  device: 'cpu' | 'cuda' | 'igpu';
  acceleration?: AccelerationMode;
  trtGptDirectory?: string;
  trtSovitsDirectory?: string;
  trtSpeakerEngine?: string;
  ggmlGptDirectory?: string;
  ggmlBinDirectory?: string;
  ggmlDevice?: 'igpu' | 'cpu';
  ovSovitsDirectory?: string;
  ovSovitsDevice?: 'cpu' | 'gpu';
  ovSovitsPrecision?: 'f32' | 'bf16';
  ovCacheDirectory?: string;
  ovFrontendDirectory?: string;
  ovBertPrecision?: 'f32' | 'bf16' | 'f16';
  ovThreads?: number;
  gptPrefillDevice?: 'igpu' | 'cpu';
  referenceNativePath?: string;
  emotionReferences?: Record<string, string>;
  fastFirstClause?: boolean;
  pipelineOverlap?: boolean;
  cacheSpeaker?: boolean;
  referenceFeaturesDirectory?: string;
  retainCudaCache?: boolean;
  trtCudaGraph?: boolean;
  g2pwDevice?: 'cpu' | 'cuda';
  bertDevice?: 'cpu' | 'cuda';
  bertCpuDtype?: 'bf16' | 'fp32';
  python: string;
  source?: string;
  stateDir: string;
  models?: { gpt: string; sovits: string; bert: string; hubert: string };
  reference?: { audio?: string; text: string; language: string };
  threads: number;
  timeoutMs: number;
}
const CUDA_ACCELERATIONS = new Set(['cuda-graph', 'trt-speaker', 'trt-gpt', 'trt-gpt-sovits']);
const ALL_ACCELERATIONS = new Set(['none', 'cuda-graph', 'trt-speaker', 'trt-gpt', 'trt-gpt-sovits', 'ggml-ov', 'ggml-ov-native', 'ov-cpu']);
const record = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x);
export function validateConfig(x: unknown): asserts x is Config {
  if (!record(x) || x.schemaVersion !== 1 || x.backend !== 'python') throw new Error('Expected schemaVersion=1 and backend=python; full native TensorRT backend is not implemented.');
  if (x.device !== 'cpu' && x.device !== 'cuda' && x.device !== 'igpu') throw new Error('device must be cpu, cuda, or igpu');
  if(x.cacheSpeaker!==undefined && typeof x.cacheSpeaker!=='boolean') throw new Error('cacheSpeaker must be boolean');
  for(const k of ['retainCudaCache','trtCudaGraph','pipelineOverlap','fastFirstClause']) if(x[k]!==undefined && typeof x[k]!=='boolean') throw new Error(`${k} must be boolean`);
  if (x.ggmlDevice !== undefined && x.ggmlDevice !== 'igpu' && x.ggmlDevice !== 'cpu') throw new Error('ggmlDevice must be igpu or cpu');
  if (x.acceleration !== undefined && !ALL_ACCELERATIONS.has(String(x.acceleration))) throw new Error('Unknown acceleration mode');
  if (x.acceleration && CUDA_ACCELERATIONS.has(String(x.acceleration)) && x.device !== 'cuda') throw new Error(`${x.acceleration} requires device=cuda`);
  if((x.acceleration==='trt-gpt' || x.acceleration==='trt-gpt-sovits') && (typeof x.trtGptDirectory!=='string' || !isAbsolute(x.trtGptDirectory))) throw new Error('GPT TRT requires an absolute resolved trtGptDirectory path');
  if(x.acceleration==='trt-gpt-sovits' && (typeof x.trtSovitsDirectory!=='string' || !isAbsolute(x.trtSovitsDirectory))) throw new Error('SoVITS TRT requires an absolute resolved trtSovitsDirectory path');
  if(x.acceleration==='trt-speaker' && (typeof x.trtSpeakerEngine!=='string' || !isAbsolute(x.trtSpeakerEngine))) throw new Error('trt-speaker requires an absolute resolved trtSpeakerEngine path');
  if (x.acceleration === 'ggml-ov') {
    if (x.device !== 'igpu') throw new Error('ggml-ov requires device=igpu');
    if (typeof x.ggmlGptDirectory !== 'string' || !isAbsolute(x.ggmlGptDirectory)) throw new Error('ggml-ov requires an absolute resolved ggmlGptDirectory path');
    if (typeof x.ovSovitsDirectory !== 'string' || !isAbsolute(x.ovSovitsDirectory)) throw new Error('ggml-ov requires an absolute resolved ovSovitsDirectory path');
  }
  if (x.acceleration === 'ggml-ov-native') {
    if (x.device !== 'igpu') throw new Error('ggml-ov-native requires device=igpu');
    if (typeof x.ggmlGptDirectory !== 'string' || !isAbsolute(x.ggmlGptDirectory)) throw new Error('ggml-ov-native requires an absolute resolved ggmlGptDirectory path');
    if (typeof x.ovSovitsDirectory !== 'string' || !isAbsolute(x.ovSovitsDirectory)) throw new Error('ggml-ov-native requires an absolute resolved ovSovitsDirectory path');
    if (typeof x.ovFrontendDirectory !== 'string' || !isAbsolute(x.ovFrontendDirectory)) throw new Error('ggml-ov-native requires an absolute resolved ovFrontendDirectory path');
    if (typeof x.referenceNativePath !== 'string' || !isAbsolute(x.referenceNativePath)) throw new Error('ggml-ov-native requires an absolute resolved referenceNativePath path');
  }
  if (x.acceleration === 'ov-cpu') {
    if (x.device !== 'cpu' && x.device !== 'igpu') throw new Error('ov-cpu requires device=cpu or device=igpu');
    if (typeof x.ovSovitsDirectory !== 'string' || !isAbsolute(x.ovSovitsDirectory)) throw new Error('ov-cpu requires an absolute resolved ovSovitsDirectory path');
  }
  if (x.emotionReferences !== undefined) {
    if (x.acceleration !== 'ggml-ov-native') throw new Error('emotionReferences requires acceleration=ggml-ov-native');
    if (!record(x.emotionReferences)) throw new Error('emotionReferences must map labels to native reference paths');
    for (const [label, path] of Object.entries(x.emotionReferences)) {
      if (!label || label.trim() !== label || /[\\/]/.test(label)) throw new Error('Invalid emotionReferences label');
      if (typeof path !== 'string' || !isAbsolute(path)) throw new Error('emotionReferences values must be absolute resolved paths');
    }
  }
  for (const key of ['ggmlGptDirectory', 'ggmlBinDirectory', 'ovSovitsDirectory', 'ovCacheDirectory', 'ovFrontendDirectory', 'referenceNativePath']) {
    if (x[key] !== undefined && (typeof x[key] !== 'string' || !isAbsolute(x[key] as string))) {
      throw new Error(`${key} must be an absolute resolved path`);
    }
  }
  if (x.ovSovitsDevice !== undefined && x.ovSovitsDevice !== 'cpu' && x.ovSovitsDevice !== 'gpu') throw new Error('ovSovitsDevice must be cpu or gpu');
  if (x.ovSovitsPrecision !== undefined && x.ovSovitsPrecision !== 'f32' && x.ovSovitsPrecision !== 'bf16') throw new Error('ovSovitsPrecision must be f32 or bf16');
  if (x.ovBertPrecision !== undefined && x.ovBertPrecision !== 'f32' && x.ovBertPrecision !== 'bf16' && x.ovBertPrecision !== 'f16') throw new Error('ovBertPrecision must be f32, bf16, or f16');
  if (x.ovThreads !== undefined && (!Number.isInteger(x.ovThreads) || Number(x.ovThreads) < 1 || Number(x.ovThreads) > 64)) throw new Error('ovThreads must be an integer in 1..64');
  if (x.gptPrefillDevice !== undefined) {
    if (x.gptPrefillDevice !== 'igpu' && x.gptPrefillDevice !== 'cpu') throw new Error('gptPrefillDevice must be igpu or cpu');
    if (x.acceleration !== 'ggml-ov-native') throw new Error('gptPrefillDevice requires acceleration=ggml-ov-native');
  }
  if (x.g2pwDevice !== undefined && x.g2pwDevice !== 'cpu' && x.g2pwDevice !== 'cuda') throw new Error('g2pwDevice must be cpu or cuda');
  if (x.device === 'cpu' && x.g2pwDevice === 'cuda') throw new Error('CPU mode cannot use CUDA G2PW');
  if (x.device === 'igpu' && x.g2pwDevice === 'cuda') throw new Error('iGPU mode cannot use CUDA G2PW');
  if (x.bertDevice !== undefined && x.bertDevice !== 'cpu' && x.bertDevice !== 'cuda') throw new Error('bertDevice must be cpu or cuda');
  if (x.device === 'cpu' && x.bertDevice === 'cuda') throw new Error('CPU mode cannot use CUDA BERT');
  if (x.device === 'igpu' && x.bertDevice === 'cuda') throw new Error('iGPU mode cannot use CUDA BERT');
  if (x.bertCpuDtype !== undefined && x.bertCpuDtype !== 'bf16' && x.bertCpuDtype !== 'fp32') throw new Error('bertCpuDtype must be bf16 or fp32');
  const isNative = x.acceleration === 'ggml-ov-native';
  for (const key of isNative ? ['python', 'stateDir'] : ['python', 'source', 'stateDir']) {
    if (typeof x[key] !== 'string' || !isAbsolute(x[key])) throw new Error(`${key} must be an absolute path`);
  }
  if(x.referenceFeaturesDirectory!==undefined) {
    if(typeof x.referenceFeaturesDirectory!=='string'||!isAbsolute(x.referenceFeaturesDirectory)) throw new Error('referenceFeaturesDirectory must be an absolute resolved path');
    const cache=relative(resolve(String(x.stateDir),'cache'),x.referenceFeaturesDirectory);
    if(!cache||cache.startsWith('..')||isAbsolute(cache)) throw new Error('referenceFeaturesDirectory must be inside stateDir/cache');
  }
  if (x.source !== undefined) {
    if (typeof x.source !== 'string' || !isAbsolute(x.source)) throw new Error('source must be an absolute path');
    const withinRuntime = relative(resolve(String(x.stateDir), 'runtimes'), String(x.source));
    if (!withinRuntime || withinRuntime.startsWith('..') || isAbsolute(withinRuntime)) throw new Error('source must be a dedicated copy inside stateDir/runtimes; run prepare-runtime.ps1');
  }
  if (!isNative || x.models !== undefined) {
    if (!record(x.models)) throw new Error('models is required');
    for (const key of ['gpt', 'sovits', 'bert', 'hubert']) if (typeof x.models[key] !== 'string' || !isAbsolute(x.models[key])) throw new Error(`models.${key} must be an absolute path`);
  }
  if (!isNative) {
    if (!record(x.reference) || typeof x.reference.audio !== 'string' || !isAbsolute(x.reference.audio) || typeof x.reference.text !== 'string' || !x.reference.text.trim() || typeof x.reference.language !== 'string' || !x.reference.language) throw new Error('reference requires absolute audio path, text and language');
  } else if (x.reference !== undefined) {
    if (!record(x.reference) || (x.reference.audio !== undefined && (typeof x.reference.audio !== 'string' || !isAbsolute(x.reference.audio))) || typeof x.reference.text !== 'string' || !x.reference.text.trim() || typeof x.reference.language !== 'string' || !x.reference.language) {
      throw new Error('reference requires text, language, and optional absolute audio path');
    }
  }
  if (!Number.isInteger(x.threads) || Number(x.threads) < 1 || Number(x.threads) > 64) throw new Error('threads must be an integer in 1..64');
  if (!Number.isInteger(x.timeoutMs) || Number(x.timeoutMs) < 1000) throw new Error('timeoutMs must be >= 1000');
}
export async function loadConfig(path: string): Promise<Config> {
  const c: unknown = JSON.parse((await readFile(path, 'utf8')).replace(/^\uFEFF/, ''));
  const base=dirname(resolve(path));
  if(record(c)) {
    for(const key of ['python','source','stateDir','trtSpeakerEngine','trtGptDirectory','trtSovitsDirectory','referenceFeaturesDirectory','ggmlGptDirectory','ggmlBinDirectory','ovSovitsDirectory','ovCacheDirectory','ovFrontendDirectory','referenceNativePath']) {
      if(typeof c[key] === 'string') c[key]=resolve(base,c[key]);
    }
    if(record(c.models)) for(const key of ['gpt','sovits','bert','hubert']) if(typeof c.models[key] === 'string') c.models[key]=resolve(base,c.models[key]);
    if(record(c.reference) && typeof c.reference.audio === 'string') c.reference.audio=resolve(base,c.reference.audio);
    if (record(c.emotionReferences)) {
      for (const [label, path] of Object.entries(c.emotionReferences)) {
        if (typeof path === 'string' && path.trim()) c.emotionReferences[label] = resolve(base, path);
      }
    }
  }
  validateConfig(c); return c;
}
export async function doctor(c: Config) {
  if (c.acceleration === 'ggml-ov-native') {
    const entries: Record<string, string> = { python: c.python };
    if (c.ggmlGptDirectory) {
      for (const name of ['manifest.json', 'weights.ggsv', 'gpt_aux.npz']) {
        entries[`ggml-gpt/${name}`] = resolve(c.ggmlGptDirectory, name);
      }
      if (c.gptPrefillDevice === 'cpu') {
        entries['ggml-gpt/prefill.onnx'] = resolve(c.ggmlGptDirectory, 'prefill.onnx');
      }
    }
    if (c.ovSovitsDirectory) {
      for (const name of ['manifest.json', 'encoder.onnx', 'flow_decoder.onnx', 'sovits_aux.npz']) {
        entries[`ov-sovits/${name}`] = resolve(c.ovSovitsDirectory, name);
      }
    }
    if (c.ovFrontendDirectory) {
      for (const name of ['manifest.json', 'bert_22l.xml', 'bert_22l.bin', 'vocab.txt', 'g2pw.xml', 'g2pw.bin']) {
        entries[`ov-frontend/${name}`] = resolve(c.ovFrontendDirectory, name);
      }
    }
    async function checkReference(name: string, path: string) {
      const refStat = await stat(path).catch(error => {
        if (error.code !== 'ENOENT') throw error;
        return null;
      });
      const isDir = refStat ? refStat.isDirectory() : !path.toLowerCase().endsWith('.npz');
      if (isDir) {
        entries[`${name}/manifest.json`] = resolve(path, 'manifest.json');
        entries[`${name}/reference_native.npz`] = resolve(path, 'reference_native.npz');
      } else {
        entries[name] = path;
      }
    }
    if (c.referenceNativePath) await checkReference('reference-native', c.referenceNativePath);
    for (const [label, path] of Object.entries(c.emotionReferences ?? {})) {
      await checkReference(`emotionReferences/${label}`, path);
    }
    if (c.ggmlBinDirectory) {
      for (const name of ['sovitskit_ggml_gpt.dll', 'ggml-vulkan.dll']) {
        entries[`ggml-bin/${name}`] = resolve(c.ggmlBinDirectory, name);
      }
    }
    return Promise.all(Object.entries(entries).map(async ([name, path]) => { try { await access(path); return { name, path, exists: true }; } catch { return { name, path, exists: false }; } }));
  }
  const source = c.source ?? '';
  const models = c.models ?? { gpt: '', sovits: '', bert: '', hubert: '' };
  const refAudio = c.reference?.audio ?? '';
  const paths = { python: c.python, source: resolve(source, 'GPT_SoVITS/TTS_infer_pack/TTS.py'), license: resolve(source, 'LICENSE'), ...models, reference: refAudio, g2pw: resolve(source, 'GPT_SoVITS/text/G2PWModel/g2pW.onnx'), languageDetector: resolve(source, 'GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin'), speaker: resolve(source, 'GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt') };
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
  if(c.acceleration==='ggml-ov' && c.ggmlGptDirectory) {
    for(const name of ['manifest.json','weights.ggsv'])
      engines[`ggml-gpt/${name}`]=resolve(c.ggmlGptDirectory,name);
  }
  if((c.acceleration==='ggml-ov'||c.acceleration==='ov-cpu') && c.ovSovitsDirectory) {
    for(const name of ['manifest.json','encoder.onnx','flow_decoder.onnx'])
      engines[`ov-sovits/${name}`]=resolve(c.ovSovitsDirectory,name);
  }
  if(c.ggmlBinDirectory) {
    for(const name of ['sovitskit_ggml_gpt.dll','ggml-vulkan.dll'])
      engines[`ggml-bin/${name}`]=resolve(c.ggmlBinDirectory,name);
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
