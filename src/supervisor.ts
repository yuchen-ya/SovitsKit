// MIT. Resident lifecycle supervisor with startup warmup and automatic crash recovery.
import type { Config } from './config.js';
import { validateSpeechInput } from './request.js';
import type { SynthesisStream } from './pcm-stream.js';
import { Session, SynthesisCancelledError, type Request, type Metrics } from './index.js';

export type SupervisedStatus = 'starting' | 'warming' | 'ready' | 'recovering' | 'closing' | 'closed' | 'failed';

export interface SupervisorHealthInfo {
  status: SupervisedStatus;
  uptimeSeconds: number;
  restartCount: number;
  completedRequests: number;
  cancelledRequests: number;
  failedRequests: number;
  lastRestartReason: string | null;
}

export interface SessionLike {
  readonly status: string;
  validateInput?(request: Request): void;
  runtimeInfo: Record<string, unknown>;
  synthesizeStream(request: Request, options?: { signal?: AbortSignal }): SynthesisStream;
  synthesize(request: Request, output: string): Promise<Metrics>;
  cancel(): Promise<boolean>;
  close(): Promise<void>;
  onFault?(listener: (error: Error) => void): () => void;
}

export interface SupervisorEvent {
  type: 'starting' | 'warming' | 'ready' | 'recovering' | 'restarted' | 'failed' | 'closing' | 'closed';
  status: SupervisedStatus;
  restartCount: number;
  reason?: string;
}

export interface SupervisorOptions {
  warmupOnStart?: boolean;
  warmupText?: string;
  warmupLanguage?: string;
  backoffMs?: number[];
  maxConsecutiveFailures?: number;
  sessionFactory?: (config: Config) => Promise<SessionLike>;
  onEvent?: (event: SupervisorEvent) => void;
}

const DEFAULT_BACKOFF_MS = [1000, 2000, 5000, 10000];

/** Sanitize internal worker errors to generic reason strings with zero paths or stack traces. */
export function sanitizeSupervisorReason(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error ?? '');
  if (/timed?\s*out/i.test(raw)) return 'Worker timed out';
  if (/exited|closed|eof|epipe|broken pipe/i.test(raw)) return 'Worker exited unexpectedly';
  if (/json|unexpected runtime event|request id mismatch|invalid pcm|base64|without pcm/i.test(raw)) return 'Worker protocol error';
  if (/missing runtime assets/i.test(raw)) return 'Missing runtime assets';
  if (/warmup/i.test(raw)) return 'Warmup failed';
  return 'Worker fault';
}

export class SupervisedSession implements SessionLike {
  private current?: SessionLike;
  private unsubscribeFault?: () => void;
  private lastRuntimeInfo: Record<string, unknown> = {};
  private _status: SupervisedStatus = 'starting';
  private readonly startedAt = Date.now();
  private restartCount = 0;
  private completedRequests = 0;
  private cancelledRequests = 0;
  private failedRequests = 0;
  private lastRestartReason: string | null = null;
  private recovering?: Promise<void>;
  private initialBoot?: Promise<void>;
  private closing?: Promise<void>;
  private sleepCancel?: () => void;
  private readyWaiters: Array<{ resolve: () => void; reject: (e: Error) => void }> = [];
  private readonly backoffMs: number[];
  private readonly maxConsecutiveFailures: number;
  private readonly factory: (config: Config) => Promise<SessionLike>;
  private readonly warmupOnStart: boolean;
  private readonly warmupText?: string;
  private readonly warmupLanguage?: string;
  private readonly onEvent?: (event: SupervisorEvent) => void;

  private constructor(private readonly config: Config, options: SupervisorOptions = {}) {
    this.warmupOnStart = Boolean(options.warmupOnStart);
    this.warmupText = options.warmupText;
    this.warmupLanguage = options.warmupLanguage;
    this.backoffMs = options.backoffMs?.length ? options.backoffMs.map(n => Math.max(0, Math.floor(n))) : DEFAULT_BACKOFF_MS;
    this.maxConsecutiveFailures = options.maxConsecutiveFailures ?? Number.POSITIVE_INFINITY;
    this.factory = options.sessionFactory ?? (cfg => Session.start(cfg));
    this.onEvent = options.onEvent;
  }

  /** Start and await initial worker boot (and optional warmup) before resolving. */
  static async start(config: Config, options: SupervisorOptions = {}): Promise<SupervisedSession> {
    const sup = new SupervisedSession(config, options);
    await sup.bootInitial();
    return sup;
  }

  /** Create a supervisor whose initial boot runs in the background so /health can report starting/warming. */
  static create(config: Config, options: SupervisorOptions = {}): SupervisedSession {
    const sup = new SupervisedSession(config, options);
    sup.initialBoot = sup.bootInitial().catch(err => {
      if (!sup.closing) sup.triggerRecovery(err);
    });
    return sup;
  }

  get status(): SupervisedStatus {
    return this._status;
  }

  get runtimeInfo(): Record<string, unknown> {
    return this.current?.runtimeInfo ?? this.lastRuntimeInfo;
  }

  healthInfo(): SupervisorHealthInfo {
    return {
      status: this._status,
      uptimeSeconds: Math.max(0, Math.floor((Date.now() - this.startedAt) / 1000)),
      restartCount: this.restartCount,
      completedRequests: this.completedRequests,
      cancelledRequests: this.cancelledRequests,
      failedRequests: this.failedRequests,
      lastRestartReason: this.lastRestartReason,
    };
  }

  whenReady(timeoutMs?: number): Promise<void> {
    if (this._status === 'ready') return Promise.resolve();
    if (this._status === 'closed' || this._status === 'closing') return Promise.reject(new Error('Supervisor closed'));
    if (this._status === 'failed') return Promise.reject(new Error('Supervisor failed'));
    return new Promise<void>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const waiter = {
        resolve: () => { if (timer) clearTimeout(timer); resolve(); },
        reject: (e: Error) => { if (timer) clearTimeout(timer); reject(e); },
      };
      this.readyWaiters.push(waiter);
      if (timeoutMs !== undefined && timeoutMs > 0) {
        timer = setTimeout(() => {
          const idx = this.readyWaiters.indexOf(waiter);
          if (idx >= 0) this.readyWaiters.splice(idx, 1);
          reject(new Error('Timed out waiting for supervisor ready'));
        }, timeoutMs);
      }
    });
  }

  private setStatus(status: SupervisedStatus, type?: SupervisorEvent['type'], reason?: string) {
    this._status = status;
    this.onEvent?.({ type: type ?? (status as SupervisorEvent['type']), status, restartCount: this.restartCount, reason });
    if (status === 'ready') {
      const waiters = this.readyWaiters.splice(0);
      for (const w of waiters) w.resolve();
    } else if (status === 'closed' || status === 'failed') {
      const waiters = this.readyWaiters.splice(0);
      const err = new Error(status === 'closed' ? 'Supervisor closed' : 'Supervisor failed');
      for (const w of waiters) w.reject(err);
    }
  }

  private async runWarmup(session: SessionLike): Promise<void> {
    if (!this.warmupOnStart) return;
    if (this.closing) return;
    this.setStatus('warming');
    const text = (this.warmupText?.trim() || this.config.reference?.text?.trim() || '你好。');
    const language = this.warmupLanguage || this.config.reference?.language || 'zh';
    try {
      const stream = session.synthesizeStream({ text, language, streaming: true });
      for await (const _chunk of stream) {
        if (this.closing) {
          await stream.return?.().catch(() => {});
          return;
        }
      }
      await stream.completed;
    } catch (err) {
      if (this.closing) return;
      throw new Error(`Warmup failed: ${sanitizeSupervisorReason(err)}`);
    }
  }

  private attachSession(session: SessionLike) {
    this.unsubscribeFault?.();
    this.unsubscribeFault = undefined;
    this.current = session;
    this.lastRuntimeInfo = session.runtimeInfo ?? {};
    if (typeof session.onFault === 'function') {
      this.unsubscribeFault = session.onFault(error => {
        if (this.current === session && !this.closing) {
          this.triggerRecovery(error);
        }
      });
    }
  }

  private async spawnAndWarm(isRecovery: boolean): Promise<SessionLike> {
    if (!isRecovery) this.setStatus('starting');
    const session = await this.factory(this.config);
    if (this.closing) {
      await session.close().catch(() => {});
      throw new Error('Supervisor closed');
    }
    this.lastRuntimeInfo = session.runtimeInfo ?? {};
    try {
      await this.runWarmup(session);
    } catch (err) {
      await session.close().catch(() => {});
      throw err;
    }
    if (this.closing) {
      await session.close().catch(() => {});
      throw new Error('Supervisor closed');
    }
    this.attachSession(session);
    return session;
  }

  private async bootInitial(): Promise<void> {
    await this.spawnAndWarm(false);
    if (!this.closing) this.setStatus('ready');
  }

  private sleepCancellable(ms: number): Promise<boolean> {
    if (this.closing) return Promise.resolve(false);
    if (ms <= 0) return Promise.resolve(true);
    return new Promise<boolean>(resolve => {
      const timer = setTimeout(() => {
        this.sleepCancel = undefined;
        resolve(!this.closing);
      }, ms);
      this.sleepCancel = () => {
        clearTimeout(timer);
        this.sleepCancel = undefined;
        resolve(false);
      };
    });
  }

  /** Trigger background crash recovery with exponential backoff. Safe to call repeatedly. */
  triggerRecovery(error: unknown): void {
    if (this.closing || this._status === 'closed') return;
    if (this.recovering) return;
    const reason = sanitizeSupervisorReason(error);
    this.lastRestartReason = reason;
    const oldSession = this.current;
    this.current = undefined;
    this.unsubscribeFault?.();
    this.unsubscribeFault = undefined;
    this.setStatus('recovering', 'recovering', reason);

    this.recovering = (async () => {
      try {
        if (oldSession) {
          await oldSession.close().catch(() => {});
        }
        let consecutiveFailures = 0;
        while (!this.closing) {
          const delay = this.backoffMs[Math.min(consecutiveFailures, this.backoffMs.length - 1)] ?? 1000;
          const ok = await this.sleepCancellable(delay);
          if (!ok || this.closing) return;
          try {
            await this.spawnAndWarm(true);
            if (this.closing) return;
            this.restartCount++;
            this.setStatus('ready', 'restarted');
            return;
          } catch (err) {
            if (this.closing) return;
            consecutiveFailures++;
            this.lastRestartReason = sanitizeSupervisorReason(err);
            if (consecutiveFailures >= this.maxConsecutiveFailures) {
              this.setStatus('failed', 'failed', this.lastRestartReason);
              return;
            }
            this.setStatus('recovering', 'recovering', this.lastRestartReason);
          }
        }
      } finally {
        this.recovering = undefined;
      }
    })();
  }

  private requireReadySession(): SessionLike {
    const s = this.current;
    if (this._status !== 'ready' || !s) {
      throw new Error('Runtime unavailable');
    }
    if (s.status !== 'ready') {
      this.triggerRecovery(new Error(`Worker exited (${s.status})`));
      throw new Error('Runtime unavailable');
    }
    return s;
  }

  validateInput(request: Request): void {
    validateSpeechInput(request, this.config);
  }

  synthesizeStream(request: Request, options: { signal?: AbortSignal } = {}): SynthesisStream {
    if (options.signal?.aborted) throw new SynthesisCancelledError();
    const session = this.requireReadySession();
    let stream: SynthesisStream;
    try {
      stream = session.synthesizeStream(request, options);
    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      if (error.name === 'AbortError') {
        this.cancelledRequests++;
      } else {
        this.failedRequests++;
        if (session.status !== 'ready') this.triggerRecovery(error);
      }
      throw error;
    }
    void stream.completed.then(
      () => {
        this.completedRequests++;
        this.lastRuntimeInfo = session.runtimeInfo ?? this.lastRuntimeInfo;
      },
      err => {
        const error = err instanceof Error ? err : new Error(String(err));
        if (error.name === 'AbortError') {
          this.cancelledRequests++;
        } else {
          this.failedRequests++;
          if (session.status !== 'ready' && this.current === session) {
            this.triggerRecovery(error);
          }
        }
      },
    );
    return stream;
  }

  async synthesize(request: Request, output: string): Promise<Metrics> {
    const session = this.requireReadySession();
    try {
      const metrics = await session.synthesize(request, output);
      this.completedRequests++;
      this.lastRuntimeInfo = session.runtimeInfo ?? this.lastRuntimeInfo;
      return metrics;
    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      if (error.name === 'AbortError') {
        this.cancelledRequests++;
      } else {
        this.failedRequests++;
        if (session.status !== 'ready' && this.current === session) {
          this.triggerRecovery(error);
        }
      }
      throw error;
    }
  }

  cancel(): Promise<boolean> {
    if (!this.current) return Promise.resolve(false);
    return this.current.cancel();
  }

  async close(): Promise<void> {
    if (this.closing) return this.closing;
    this.setStatus('closing');
    this.sleepCancel?.();
    this.unsubscribeFault?.();
    this.unsubscribeFault = undefined;
    this.closing = (async () => {
      const s = this.current;
      this.current = undefined;
      if (s) {
        await s.close().catch(() => {});
      }
      if (this.recovering) {
        await this.recovering.catch(() => {});
      }
      if (this.initialBoot) {
        await this.initialBoot.catch(() => {});
      }
      // Close any session that might have been attached concurrently during shutdown.
      const trailing = this.current as SessionLike | undefined;
      this.current = undefined;
      if (trailing) {
        await trailing.close().catch(() => {});
      }
      this.setStatus('closed');
    })();
    return this.closing;
  }
}
