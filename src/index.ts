import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { resolve, dirname } from 'node:path';
import { mkdir, open, unlink, copyFile } from 'node:fs/promises';
import { constants } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { validateConfig, doctor, pythonEnvironment, type Config } from './config.js';
import { wavHeader } from './wav.js';
import { validateSpeechInput, type Request } from './request.js';
export type { Request, SpeechSegment } from './request.js';
import { pcmStream, type SynthesisStream } from './pcm-stream.js';
import { Playback } from './playback.js';
export type { PcmChunk, SynthesisStream } from './pcm-stream.js';
export { WasapiPlayer, type WasapiOptions, type PlaybackResult, type PlaybackSource } from './wasapi.js';
export { loadConfig, doctor, init, UPSTREAM_COMMIT, type Config, type AccelerationMode } from './config.js';
export { createLocalServer, type LocalServerOptions, type BusyPolicy } from './server.js';
export {
  SupervisedSession,
  sanitizeSupervisorReason,
  type SupervisorOptions,
  type SupervisorHealthInfo,
  type SupervisedStatus,
  type SupervisorEvent,
  type SessionLike,
} from './supervisor.js';
export { VoicePool, type VoicePoolOptions, type VoiceRequest } from './voice-pool.js';
export { VoiceLibrary } from './voices.js';
export { exportVoiceReference } from './voice-export.js';
export { fingerprint } from './provenance.js';

export interface Metrics { kind: 'real'; backend: 'python'; device: string; accelerationRequested: string; accelerationUsed: string; accelerationSetupMs: number; accelerationCalls: number; trtSpeakerCalls: number; trtSpeakerFallbackCalls: number; fallbackReason: string | null; loadMs: number; requestToFirstPcmMs: number; totalMs: number; pcmBytes: number; sampleRate: number; audioSeconds: number; rtf: number; chunks: number; speakerEmbeddingCalls: number; speakerEmbeddingMs: number; torchPeakAllocatedBytes: number | null; torchAllocatedDeltaBytes: number | null }
type Event = { event: string; [key: string]: unknown };
export interface ReferenceFeaturesMetrics { status:string;identityMs:number;buildMs:number;loadMs:number;reason:string|null }
export interface Metrics { referenceFeatures?:ReferenceFeaturesMetrics;requestId:number; firstPcmBytes:number; firstPcmAudioSeconds:number; pcmTimeline?:Array<{atMs:number;bytes:number}>; speakerEmbeddingCacheHits?: number; profile?: Record<string,number>|null; graphState?: unknown; torchReservedBytes?: number | null; torchAllocatedBytes?: number | null; igpuDevice?: string | null; ggmlModules?: string[]; ovModules?: string[]; ovSovitsDevice?: string | null; ovSovitsPrecision?: string | null; ovBertPrecision?: string | null; ovThreads?: number | null; gptPrefillDevice?: string | null; pipelineOverlap?: boolean; zeroTorch?: boolean; rssMiB?: number | null }
type Waiter = { resolve: (value: Event) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> };
const B64_TABLE = new Uint8Array(128).fill(255);
for (let i = 0; i < 26; i++) { B64_TABLE[65 + i] = i; B64_TABLE[97 + i] = i + 26; }
for (let i = 0; i < 10; i++) B64_TABLE[48 + i] = i + 52;
B64_TABLE[43] = 62;
B64_TABLE[47] = 63;

function isStrictBase64(s: string): boolean {
  const len = s.length;
  if (len === 0) return true;
  if ((len & 3) !== 0) return false;
  let dataEnd = len;
  if (s.charCodeAt(len - 1) === 61) {
    dataEnd = len - 1;
    if (s.charCodeAt(len - 2) === 61) {
      dataEnd = len - 2;
      const c = s.charCodeAt(len - 3);
      if (c >= 128 || B64_TABLE[c] === 255 || (B64_TABLE[c]! & 0x0f) !== 0) return false;
    } else {
      const c = s.charCodeAt(len - 2);
      if (c >= 128 || B64_TABLE[c] === 255 || (B64_TABLE[c]! & 0x03) !== 0) return false;
    }
  }
  for (let i = 0; i < dataEnd; i++) {
    const c = s.charCodeAt(i);
    if (c >= 128 || B64_TABLE[c] === 255) return false;
  }
  return true;
}

export class SynthesisCancelledError extends Error {
  constructor() { super('Synthesis cancelled'); this.name='AbortError'; }
}
export class Session {
  private child: ChildProcessWithoutNullStreams;
  private queue: Event[] = [];
  private waiter?: Waiter;
  private failure?: Error;
  private busy = false;
  private closed = false;
  private childClosed = false;
  private closing?: Promise<void>;
  private loadMs = 0;
  private requestSequence=0;
  private activeRequestId?: number;
  private reserveMs = 0;
  private wakePlayback?: (incoming?: Event) => void;
  private cancelRequested=false;
  private finishing=false;
  private streamDiscard?: () => void;
  private cancellation?: {promise:Promise<boolean>;resolve:(cancelled:boolean)=>void};
  private faultListeners = new Set<(error: Error) => void>();
  runtimeInfo: Record<string, unknown> = {};
  /** Lifecycle only; deliberately excludes private runtime errors and paths. */
  get status(): 'ready' | 'failed' | 'closed' { return this.closed ? 'closed' : this.failure || this.childClosed ? 'failed' : 'ready'; }
  /** Subscribe to unexpected runtime faults (worker crash, exit, or fatal IPC error). */
  onFault(listener: (error: Error) => void): () => void {
    this.faultListeners.add(listener);
    return () => { this.faultListeners.delete(listener); };
  }
  private constructor(private config: Config, child?: ChildProcessWithoutNullStreams) {
    const workerScript = config.acceleration === 'ggml-ov-native' ? '../python/worker_igpu_native.py' : '../python/worker.py';
    const worker = fileURLToPath(new URL(workerScript, import.meta.url));
    const deviceEnv: NodeJS.ProcessEnv =
      config.device === 'cpu'
        ? { CUDA_VISIBLE_DEVICES: '' }
        : config.device === 'igpu'
          ? { CUDA_VISIBLE_DEVICES: '', VK_LOADER_LAYERS_DISABLE: '~implicit~' }
          : {};
    if (config.ggmlBinDirectory) deviceEnv.SOVITSKIT_GGML_BIN_DIR = config.ggmlBinDirectory;
    const env: NodeJS.ProcessEnv = pythonEnvironment({ PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', PYTHONDONTWRITEBYTECODE: '1', HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', HF_HOME: resolve(config.stateDir, 'cache/huggingface'), TORCH_HOME: resolve(config.stateDir, 'cache/torch'), NUMBA_CACHE_DIR: resolve(config.stateDir, 'cache/numba'), MPLCONFIGDIR: resolve(config.stateDir, 'cache/matplotlib'), OMP_NUM_THREADS: String(config.threads), MKL_NUM_THREADS: String(config.threads), ...deviceEnv });
    // Preserve explicit driver policy; isolate default PTX JIT entries from other apps.
    if (config.device === 'cuda' && !env.CUDA_CACHE_PATH) env.CUDA_CACHE_PATH = resolve(config.stateDir, 'cache/cuda-driver');
    if (config.device === 'cuda' && !env.PYTORCH_CUDA_ALLOC_CONF) env.PYTORCH_CUDA_ALLOC_CONF = 'max_split_size_mb:32,garbage_collection_threshold:0.6';
    this.child = child ?? spawn(config.python, ['-B', '-u', worker], { cwd: config.source ?? config.stateDir, env, windowsHide: true, shell: false });
    if (env.SOVITSKIT_WORKER_STDERR==='1') this.child.stderr.pipe(process.stderr,{end:false});
    else this.child.stderr.resume();
    this.child.stdin.on('error', e => this.abort(e));
    this.child.stdout.on('error', e => this.abort(e));
    this.child.on('error', e => this.abort(e));
    this.child.on('close', (code, signal) => { this.childClosed=true; this.fail(new Error(`Runtime exited (${code ?? signal})`),false); });
    createInterface({ input: this.child.stdout, crlfDelay: Infinity }).on('line', line => {
      try {
        const event = JSON.parse(line) as Event;
        if (event.event === 'error') { this.abort(new Error(String(event.message))); return; }
        if (!['ready', 'pcm', 'done', 'cancelled'].includes(event.event)) throw new Error('Unexpected runtime event');
        if (!event.pause) this.wakePlayback?.(event);
        if (this.waiter) { const w = this.waiter; this.waiter = undefined; clearTimeout(w.timer); w.resolve(event); } else { this.queue.push(event); if(this.queue.length>=2) this.child.stdout.pause(); }
      } catch (e) { this.abort(e instanceof Error ? e : new Error(String(e))); }
    });
  }
  private fail(e: Error, discard=true) {
    this.wakePlayback?.();
    if(discard) this.queue.length=0;
    const isFirstFailure = !this.failure;
    if (isFirstFailure) this.failure = e;
    if (this.waiter) { clearTimeout(this.waiter.timer); this.waiter.reject(e); this.waiter = undefined; }
    if (isFirstFailure && !this.closed && this.faultListeners.size > 0) {
      for (const listener of [...this.faultListeners]) {
        try { listener(e); } catch { /* ignore listener errors */ }
      }
    }
  }
  private abort(e: Error) { this.fail(e); this.streamDiscard?.(); this.child.kill(); }
  private next(): Promise<Event> {
    const e = this.queue.shift(); if (e) { if(this.queue.length<2) this.child.stdout.resume(); return Promise.resolve(e); }
    if (this.failure) return Promise.reject(this.failure);
    return new Promise((resolve, reject) => { const timer = setTimeout(() => this.abort(new Error('Runtime timed out')), this.config.timeoutMs); this.waiter = { resolve, reject, timer }; });
  }
  static async start(config: Config): Promise<Session> {
    validateConfig(config);
    const missing = (await doctor(config)).filter(p => !p.exists); if (missing.length) throw new Error(`Missing runtime assets: ${missing.map(p => p.name).join(', ')}; run doctor.`);
    await mkdir(config.stateDir, { recursive: true });
    if (config.device === 'cuda' && !process.env.CUDA_CACHE_PATH) await mkdir(resolve(config.stateDir, 'cache/cuda-driver'), { recursive: true });
    const s = new Session(config);
    s.child.stdin.write(JSON.stringify(config) + '\n');
    try { const e = await s.next(); if (e.event !== 'ready') throw new Error('Runtime did not initialize'); s.loadMs = Number(e.loadMs); s.runtimeInfo = e; return s; } catch(e) { await s.close(); throw e; }
  }
  validateInput(request: Request): void {
    validateSpeechInput(request, this.config);
  }
  private reserve(request: Request) {
    if (this.busy) throw new Error('Session is busy; use sequential requests');
    if (this.closed || this.failure) throw this.failure ?? new Error('Session closed');
    if (request.streaming && this.config.acceleration === 'cuda-graph') throw new Error('Upstream CUDA Graph is non-stream only; use acceleration=none for streaming');
    this.validateInput(request);
    if (request.seed !== undefined && (!Number.isInteger(request.seed) || request.seed < 0 || request.seed > 0xffffffff)) throw new Error('seed must be uint32');
    if (request.topK !== undefined && (!Number.isInteger(request.topK) || request.topK < 1)) throw new Error('topK must be a positive integer');
    if (request.topP !== undefined && !(request.topP > 0 && request.topP <= 1)) throw new Error('topP must be in (0,1]');
    if (request.temperature !== undefined && !(request.temperature > 0 && Number.isFinite(request.temperature))) throw new Error('temperature must be positive');
    this.busy=true; this.cancelRequested=false; this.finishing=false;
  }
  private release(cancelled: boolean) {
    this.busy=false; this.activeRequestId=undefined; this.finishing=false; this.streamDiscard=undefined;
    this.cancellation?.resolve(cancelled); this.cancellation=undefined;
  }
  private async waitForAudio(ms: number, progressive: boolean) {
    // Under contention, a second tiny block may not cover the next, larger
    // render. The existing stdout queue can hold two events without growing.
    const needed = progressive ? 2 : 1;
    if (ms <= 0 || this.failure || this.queue.filter(e => !e.pause).length >= needed ||
        this.queue.some(e => e.event !== 'pcm')) return;
    await new Promise<void>(resolve => {
      const timer = setTimeout(resolve, ms);
      this.wakePlayback = incoming => {
        if (incoming?.event === 'pcm' && this.queue.length + 1 < needed) return;
        clearTimeout(timer);
        resolve();
      };
    });
    this.wakePlayback = undefined;
  }
  /** Real PCM16 stream. Consume or close it; at most one request runs per Session. */
  synthesizeStream(request: Request, options: {signal?: AbortSignal} = {}): SynthesisStream {
    if(options.signal?.aborted) throw new SynthesisCancelledError();
    const input={...request,streaming:request.streaming??true};
    this.reserve(input);
    return this.startStream(input,options.signal,true);
  }
  private startStream(request: Request, signal: AbortSignal | undefined, release: boolean): SynthesisStream {
    this.activeRequestId=++this.requestSequence;
    const id=this.activeRequestId;
    let settle!: (value: Metrics)=>void, reject!: (reason: Error)=>void;
    const completed=new Promise<Metrics>((resolve,rejected)=>{settle=resolve;reject=rejected;});
    // Iterator-only users still observe failures through next().
    void completed.catch(()=>{});
    const pipe=pcmStream(id,completed,()=>{ if(this.activeRequestId!==id) return Promise.resolve(false); void this.cancel(); return Promise.resolve(true); });
    this.streamDiscard=()=>{ this.wakePlayback?.(); pipe.discard(); };
    const onAbort=()=>{if(this.activeRequestId===id) void this.cancel();};
    signal?.addEventListener('abort',onAbort,{once:true});
    const t0=performance.now();
    // Only the live iterator is played. File synthesis must never wait for a player.
    const playback = release && request.streaming && this.runtimeInfo.dynamicScheduling
      ? new Playback(this.reserveMs) : undefined;
    const feedback = (bufferedMs: number) => {
      this.child.stdin.write(JSON.stringify({ playback: id, bufferedMs }) + '\n');
    };
    if (playback) {
      pipe.iterator.reportBufferedMs = ms => {
        if (this.activeRequestId !== id || this.closed || this.failure || this.cancelRequested) return;
        playback.report(performance.now() - t0, ms);
        feedback(ms);
      };
    }
    this.child.stdin.write(JSON.stringify({ ...request, id, _urgent: playback?.urgent, seed: request.seed ?? 9001, topK: request.topK ?? 5, topP: request.topP ?? 0.8, temperature: request.temperature ?? 0.7 })+'\n');
    if(signal?.aborted) onAbort();
    void (async (): Promise<Metrics> => {
      let first: number|undefined,firstBytes=0,bytes=0,rate=0,chunks=0,cancelled=false;
      const timeline:Array<{atMs:number;bytes:number}>=[];
      try {
        for(;;) {
          const e=await this.next();
          if(e.id!==id) throw new Error('Runtime request id mismatch; refusing stale PCM');
          if(e.event==='cancelled') {
            if(!this.cancelRequested) throw new Error('Unexpected cancellation acknowledgement');
            throw new SynthesisCancelledError();
          }
          if(e.event==='pcm') {
            const sr=e.sampleRate;
            if(typeof sr!=='number'||!Number.isInteger(sr)||sr<8000||sr>192000) throw new Error('Invalid PCM sampleRate');
            if(typeof e.data!=='string' || !isStrictBase64(e.data)) throw new Error('Invalid PCM base64');
            const pcm=Buffer.from(e.data,'base64');
            if(!pcm.length) continue;
            if(pcm.length%2 || (rate && sr!==rate)) throw new Error('Invalid PCM stream');
            if(this.cancelRequested) continue;
            const durationMs = pcm.length * 500 / sr;
            if (first === undefined && playback) {
              const nextBlockMs = typeof e.nextBlockMs === 'number' ? e.nextBlockMs : undefined;
              const cpu = typeof e.startupCpuPercent === 'number' ? e.startupCpuPercent : undefined;
              const delay = playback.startDelay(performance.now() - t0, durationMs, nextBlockMs, cpu);
              await this.waitForAudio(delay, nextBlockMs !== undefined);
              if (this.failure) throw this.failure;
              if (this.cancelRequested) continue;
            }
            const atMs = performance.now() - t0;
            if(first===undefined) { first=atMs;firstBytes=pcm.length; }
            const estimate = playback?.deliver(atMs, durationMs);
            if (estimate !== undefined) feedback(estimate);
            if(process.env.SOVITSKIT_RECORD_PCM_TIMELINE==='1') timeline.push({atMs,bytes:pcm.length});
            rate=sr;bytes+=pcm.length;chunks++;
            await pipe.push({requestId:id,format:'s16le',channels:1,sampleRate:sr,pcm});
          } else if(e.event==='done') {
            this.finishing=true;
            if(this.cancelRequested) throw new SynthesisCancelledError();
            const total=performance.now()-t0;
            if(!bytes||!rate||first===undefined) throw new Error('Runtime completed without PCM');
            if (playback) {
              this.reserveMs = playback.nextReserve();
              e.profile = { ...e.profile as Record<string, number>, ...playback.metrics() };
            }
            const seconds=bytes/(rate*2);
            if(typeof e.rssMiB==='number' && Number.isFinite(e.rssMiB)) this.runtimeInfo={...this.runtimeInfo,rssMiB:e.rssMiB};
            const igpuDevice = (e.igpuDevice ?? this.runtimeInfo.igpuDevice) as string | null | undefined;
            const ggmlModules = Array.isArray(e.ggmlModules) ? e.ggmlModules as string[] : Array.isArray(this.runtimeInfo.ggmlModules) ? this.runtimeInfo.ggmlModules as string[] : undefined;
            const ovModules = Array.isArray(e.ovModules) ? e.ovModules as string[] : Array.isArray(this.runtimeInfo.ovModules) ? this.runtimeInfo.ovModules as string[] : undefined;
            const ovSovitsDevice = (e.ovSovitsDevice ?? this.runtimeInfo.ovSovitsDevice) as string | null | undefined;
            const ovSovitsPrecision = (e.ovSovitsPrecision ?? this.runtimeInfo.ovSovitsPrecision) as string | null | undefined;
            const ovBertPrecision = (e.ovBertPrecision ?? this.runtimeInfo.ovBertPrecision) as string | null | undefined;
            const ovThreads = typeof e.ovThreads === 'number' && Number.isInteger(e.ovThreads) ? e.ovThreads : (typeof this.runtimeInfo.ovThreads === 'number' && Number.isInteger(this.runtimeInfo.ovThreads) ? this.runtimeInfo.ovThreads : undefined);
            const gptPrefillDevice = (e.gptPrefillDevice ?? this.runtimeInfo.gptPrefillDevice) as string | null | undefined;
            const pipelineOverlap = typeof e.pipelineOverlap === 'boolean' ? e.pipelineOverlap : (typeof this.runtimeInfo.pipelineOverlap === 'boolean' ? this.runtimeInfo.pipelineOverlap : undefined);
            const zeroTorch = typeof e.zeroTorch === 'boolean' ? e.zeroTorch : (typeof this.runtimeInfo.zeroTorch === 'boolean' ? this.runtimeInfo.zeroTorch : undefined);
            const rssMiB = typeof e.rssMiB === 'number' && Number.isFinite(e.rssMiB) ? e.rssMiB : (typeof this.runtimeInfo.rssMiB === 'number' && Number.isFinite(this.runtimeInfo.rssMiB) ? this.runtimeInfo.rssMiB : undefined);
            return { referenceFeatures:(e.referenceFeatures??undefined) as ReferenceFeaturesMetrics|undefined,firstPcmBytes:firstBytes,firstPcmAudioSeconds:firstBytes/(rate*2),pcmTimeline:timeline.length?timeline:undefined,requestId:this.activeRequestId!,graphState:e.graphState,kind: 'real', backend: 'python', device: this.config.device, speakerEmbeddingCacheHits:Number(e.speakerEmbeddingCacheHits??0),profile:e.profile as Record<string,number>|null,accelerationRequested: String(e.accelerationRequested ?? 'none'), accelerationUsed: String(e.accelerationUsed ?? 'none'), accelerationSetupMs: Number(e.accelerationSetupMs ?? 0), accelerationCalls: Number(e.accelerationCalls ?? 0), trtSpeakerCalls:Number(e.trtSpeakerCalls??0), trtSpeakerFallbackCalls:Number(e.trtSpeakerFallbackCalls??0), fallbackReason: e.fallbackReason as string | null, loadMs: this.loadMs, requestToFirstPcmMs: first!, totalMs: total, pcmBytes: bytes, sampleRate: rate, audioSeconds: seconds, rtf: total / 1000 / seconds, chunks, speakerEmbeddingCalls: Number(e.speakerEmbeddingCalls), speakerEmbeddingMs: Number(e.speakerEmbeddingMs), torchPeakAllocatedBytes: e.torchPeakAllocatedBytes as number | null, torchAllocatedDeltaBytes: e.torchAllocatedDeltaBytes as number | null, torchReservedBytes: (e.torchReservedBytes ?? null) as number | null, torchAllocatedBytes: (e.torchAllocatedBytes ?? null) as number | null, ...(igpuDevice !== undefined ? { igpuDevice } : {}), ...(ggmlModules !== undefined ? { ggmlModules } : {}), ...(ovModules !== undefined ? { ovModules } : {}), ...(ovSovitsDevice !== undefined ? { ovSovitsDevice } : {}), ...(ovSovitsPrecision !== undefined ? { ovSovitsPrecision } : {}), ...(ovBertPrecision !== undefined ? { ovBertPrecision } : {}), ...(ovThreads !== undefined ? { ovThreads } : {}), ...(gptPrefillDevice !== undefined ? { gptPrefillDevice } : {}), ...(pipelineOverlap !== undefined ? { pipelineOverlap } : {}), ...(zeroTorch !== undefined ? { zeroTorch } : {}), ...(rssMiB !== undefined ? { rssMiB } : {}) };
          } else throw new Error('Unexpected event during synthesis');
        }
      } catch(e) {
        const error=e instanceof Error ? e : new Error(String(e));
        cancelled=error instanceof SynthesisCancelledError;
        if(!cancelled) this.abort(error);
        throw error;
      } finally {
        signal?.removeEventListener('abort',onAbort);
        if(release) this.release(cancelled);
      }
    })().then(metrics=>{pipe.end();settle(metrics);},error=>{pipe.end(error);reject(error);});
    return pipe.iterator;
  }
  /** File output consumes the same parser, PCM queue and request cancellation. */
  async synthesize(request: Request, output: string): Promise<Metrics> {
    this.reserve(request);
    const dest=resolve(output),partial=dest+'.part';let file,stream:SynthesisStream|undefined,complete=false,cancelled=false;
    try {
      await mkdir(dirname(dest),{recursive:true});
      file=await open(partial,'wx');await file.write(Buffer.alloc(44));
      if(this.cancelRequested) throw new SynthesisCancelledError();
      stream=this.startStream(request,undefined,false);
      for await(const chunk of stream) {
        let written=0;while(written<chunk.pcm.length) written+=(await file.write(chunk.pcm,written)).bytesWritten;
      }
      const metrics=await stream.completed;
      await file.write(wavHeader(metrics.pcmBytes,metrics.sampleRate),0,44,0);await file.close();file=undefined;
      await copyFile(partial,dest,constants.COPYFILE_EXCL);await unlink(partial);complete=true;
      return metrics;
    } catch(e) {cancelled=e instanceof SynthesisCancelledError;throw e;}
    finally {
      if(file) {await file.close();await unlink(partial).catch(()=>{});}
      if(!complete && stream) await unlink(partial).catch(()=>{});
      this.release(cancelled);
    }
  }
  /** Cancel only the active request; resolves after acknowledgement and file cleanup. */
  cancel(): Promise<boolean> {
    if(!this.busy || this.closed || this.finishing) return Promise.resolve(false);
    if(this.cancellation) return this.cancellation.promise;
    let resolve!: (cancelled:boolean)=>void;
    const promise=new Promise<boolean>(r=>{resolve=r}); this.cancellation={promise,resolve}; this.cancelRequested=true;
    this.streamDiscard?.();
    if(this.activeRequestId!==undefined) this.child.stdin.write(JSON.stringify({cancel:this.activeRequestId})+'\n');
    return promise;
  }
  async close() {
    if(this.closing) return this.closing;
    this.closed=true;
    this.faultListeners.clear();
    this.streamDiscard?.();
    this.fail(new Error('Session closed'));
    this.child.stdin.end();
    if (this.childClosed) return;
    this.closing=new Promise<void>((resolve,reject)=>{
      const kill=setTimeout(()=>this.child.kill(),3000);
      const limit=setTimeout(()=>{clearTimeout(kill);reject(new Error('Runtime did not close after termination'));},6000);
      this.child.once('close',()=>{clearTimeout(kill);clearTimeout(limit);resolve();});
    });
    return this.closing;
  }
}
