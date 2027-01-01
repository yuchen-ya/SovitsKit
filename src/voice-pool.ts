// MIT. One active request, with independent resident workers for configured voices.
import type { Config } from './config.js';
import { Session, SynthesisCancelledError, type Metrics, type Request } from './index.js';
import type { SynthesisStream } from './pcm-stream.js';
import { InvalidSpeechInput, validateSpeechInput } from './request.js';
import { SupervisedSession, type SessionLike } from './supervisor.js';
import { validVoiceName } from './voices.js';

export type VoiceRequest = Request & { voice?: string };

export interface VoicePoolOptions {
  defaultVoice?: string;
  keep?: string[];
  idleMs?: number;
  supervised?: boolean;
  warmup?: boolean;
  factory?: (config: Config) => Promise<SessionLike>;
}

interface Worker {
  ready: Promise<SessionLike>;
  session?: SessionLike;
  timer?: NodeJS.Timeout;
}

export class VoicePool implements SessionLike {
  readonly defaultVoice: string;
  private readonly keep: Set<string>;
  private readonly idleMs: number;
  private readonly workers = new Map<string, Worker>();
  private readonly retiring = new Map<string, Promise<void>>();
  private sequence = 0;
  private lastVoice?: string;
  private active?: { requestId: number; cancel: () => Promise<boolean> };
  private closing?: Promise<void>;
  private closed = false;

  private constructor(private readonly configs: Map<string, Config>, private readonly options: VoicePoolOptions) {
    for (const name of configs.keys()) {
      if (!validVoiceName(name)) throw new Error('Invalid voice name');
    }
    const name = options.defaultVoice ?? configs.keys().next().value;
    if (!name || !configs.has(name)) throw new Error('defaultVoice must be a configured voice');
    this.defaultVoice = name;
    this.keep = new Set(options.keep);
    for (const voice of this.keep) {
      if (!configs.has(voice)) throw new Error('keep must contain only configured voices');
    }
    this.idleMs = options.idleMs ?? 300000;
    if (!Number.isInteger(this.idleMs) || this.idleMs < 0 || this.idleMs > 2147483647) {
      throw new Error('idleMs must be an integer in 0..2147483647');
    }
  }

  static async start(configs: Map<string, Config>, options: VoicePoolOptions = {}): Promise<VoicePool> {
    const pool = new VoicePool(new Map(configs), options);
    try {
      for (const name of pool.keep) await pool.acquire(name).ready;
      return pool;
    } catch (error) {
      await pool.close();
      throw error;
    }
  }

  get status() { return this.closed ? 'closed' : this.closing ? 'closing' : 'ready'; }

  get loadedVoices() {
    return [...this.workers].filter(([, worker]) => worker.session?.status === 'ready').map(([name]) => name);
  }

  get runtimeInfo() {
    return this.workers.get(this.lastVoice ?? this.defaultVoice)?.session?.runtimeInfo ?? {};
  }

  private async load(config: Config): Promise<SessionLike> {
    const { factory = Session.start, supervised, warmup } = this.options;
    if (supervised) return SupervisedSession.start(config, { sessionFactory: factory, warmupOnStart: warmup });
    const session = await factory(config);
    if (!warmup) return session;
    try {
      const stream = session.synthesizeStream({ text: config.reference?.text ?? '你好。', language: config.reference?.language ?? 'zh' });
      for await (const _chunk of stream) { /* discard warmup PCM */ }
      await stream.completed;
      return session;
    } catch (error) {
      await session.close();
      throw error;
    }
  }

  private acquire(name: string): Worker {
    const current = this.workers.get(name);
    if (current) {
      clearTimeout(current.timer);
      return current;
    }
    // Share a pending cold start if a cancelled request is immediately retried.
    const ready = (this.retiring.get(name) ?? Promise.resolve()).then(() => this.load(this.configs.get(name)!));
    const worker: Worker = { ready };
    this.workers.set(name, worker);
    void ready.then(
      session => { worker.session = session; },
      () => { if (this.workers.get(name) === worker) this.workers.delete(name); },
    );
    return worker;
  }

  private retire(name: string, worker: Worker) {
    clearTimeout(worker.timer);
    this.workers.delete(name);
    // A failed startup has no worker to close. Its caller already receives the error.
    const closing = worker.ready.then(session => session.close(), () => {}).finally(() => {
      if (this.retiring.get(name) === closing) this.retiring.delete(name);
    });
    this.retiring.set(name, closing);
    return closing;
  }

  private release(name: string, worker: Worker) {
    if (this.workers.get(name) !== worker) return;
    const retire = () => {
      void this.retire(name, worker).catch(() => process.emitWarning('Failed to close idle voice worker'));
    };
    if (worker.session?.status === 'failed' || (!this.keep.has(name) && this.idleMs === 0)) retire();
    else if (!this.keep.has(name)) worker.timer = setTimeout(retire, this.idleMs).unref();
  }

  private resolveVoice(request: VoiceRequest) {
    const name = request.voice === undefined || request.voice === 'default' ? this.defaultVoice : request.voice;
    const config = this.configs.get(name);
    if (!config) throw new InvalidSpeechInput('voice must be a configured name');
    validateSpeechInput(request, config);
    return name;
  }

  validateInput(request: VoiceRequest): void {
    this.resolveVoice(request);
  }

  private dispatch(request: VoiceRequest, output?: string, signal?: AbortSignal) {
    if (signal?.aborted) throw new SynthesisCancelledError();
    if (this.closing) throw new Error('Voice pool closed');
    if (this.active) throw new Error('Session is busy; use sequential requests');
    const name = this.resolveVoice(request);
    const { voice, ...input } = request;
    const worker = this.acquire(name);
    this.lastVoice = name;
    const requestId = ++this.sequence;
    let running: SessionLike | undefined;
    let playing: SynthesisStream | undefined;
    let abortLoad!: () => void;
    let cancelled = false;
    const interrupted = new Promise<never>((_, reject) => {
      abortLoad = () => { cancelled = true; reject(new SynthesisCancelledError()); };
    });
    // Cancellation while loading releases the HTTP slot without ever dispatching stale text.
    const started = Promise.race([worker.ready, interrupted]).then(session => {
      if (cancelled) throw new SynthesisCancelledError();
      running = session;
      if (output !== undefined) return { completed: session.synthesize(input, output), stream: undefined };
      const stream = session.synthesizeStream(input);
      playing = stream;
      return { completed: stream.completed, stream };
    });
    const completed = started.then(result => result.completed).then(metrics => ({ ...metrics, requestId })).finally(() => {
      signal?.removeEventListener('abort', onAbort);
      this.active = undefined;
      this.release(name, worker);
    });
    const cancel = async () => {
      if (running) {
        if (!await running.cancel()) return false;
      } else {
        abortLoad();
      }
      // Make an immediate retry safe even when the worker acknowledges before its iterator finishes.
      return completed.then(() => false, error => error.name === 'AbortError');
    };
    const onAbort = () => { void cancel(); };
    signal?.addEventListener('abort', onAbort, { once: true });
    this.active = { requestId, cancel };
    return { requestId, started, completed, reportBufferedMs: (ms: number) => playing?.reportBufferedMs?.(ms) };
  }

  synthesizeStream(request: VoiceRequest, options: { signal?: AbortSignal } = {}): SynthesisStream {
    const { requestId, started, completed, reportBufferedMs } = this.dispatch(request, undefined, options.signal);
    void completed.catch(() => {}); // Iterator-only callers receive the same failure through next().
    const pool = this;
    let returned = false;
    return {
      requestId, completed, reportBufferedMs,
      [Symbol.asyncIterator]() { return this; },
      async next() {
        if (returned) return { done: true, value: undefined };
        const result = await (await started).stream!.next();
        if (result.done) return result;
        return { done: false, value: { ...result.value, requestId } };
      },
      async return() {
        returned = true;
        if (pool.active?.requestId === requestId) await pool.cancel();
        await completed.catch(error => { if (error.name !== 'AbortError') throw error; });
        return { done: true, value: undefined };
      },
      async throw(error) { await this.return!(); throw error; },
    };
  }

  async synthesize(request: VoiceRequest, output: string): Promise<Metrics> {
    return this.dispatch(request, output).completed;
  }

  cancel(): Promise<boolean> {
    return this.active?.cancel() ?? Promise.resolve(false);
  }

  close(): Promise<void> {
    if (!this.closing) {
      const cancellation = this.cancel();
      const retiring = [...this.retiring.values()];
      for (const [name, worker] of this.workers) retiring.push(this.retire(name, worker));
      this.closing = Promise.all([cancellation, ...retiring]).then(() => { this.closed = true; });
    }
    return this.closing;
  }
}
