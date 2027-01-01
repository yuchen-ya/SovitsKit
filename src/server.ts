// MIT. Local resident TTS HTTP service supporting reject, bounded queue, and preempt busy policies.
import { createServer, type ServerResponse, type IncomingMessage } from 'node:http';
import { randomUUID } from 'node:crypto';
import type { Session, Metrics } from './index.js';
import { InvalidSpeechInput, validateSpeechInput } from './request.js';
import type { SynthesisStream } from './pcm-stream.js';
import type { SupervisedSession, SessionLike, SupervisorHealthInfo } from './supervisor.js';
import { VoicePool, type VoiceRequest } from './voice-pool.js';

export type BusyPolicy = 'reject' | 'queue' | 'preempt';

export interface LocalServerOptions {
  host?: string;
  port?: number;
  busyPolicy?: BusyPolicy;
  queueCapacity?: number;
  idleTimeoutMs?: number;
}

interface ActiveExecution {
  id: string;
  playbackId: string | undefined;
  stream: SynthesisStream;
  done: Promise<void>;
  resolveDone: () => void;
}

interface QueuedWaiter {
  id: string;
  response: ServerResponse;
  grant: () => void;
  abort: (status: number, error: string) => void;
  cleanup: () => void;
}

function json(response: ServerResponse, status: number, value: unknown) {
  if (!response.destroyed && !response.headersSent) {
    response.writeHead(status, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' }).end(JSON.stringify(value));
  }
}

async function body(request: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let bytes = 0;
  for await (const chunk of request) {
    bytes += chunk.length;
    if (bytes > 65536) throw new Error('Request body exceeds 64 KiB');
    chunks.push(chunk);
  }
  const value = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Expected a JSON object');
  return value;
}

async function write(response: ServerResponse, pcm: Buffer) {
  if (response.destroyed) throw new Error('Client disconnected');
  if (response.write(pcm)) return;
  await new Promise<void>((resolve, reject) => {
    const clean = () => {
      response.off('drain', drain);
      response.off('close', close);
      response.off('error', error);
    };
    const drain = () => { clean(); resolve(); };
    const close = () => { clean(); reject(new Error('Client disconnected')); };
    const error = (e: Error) => { clean(); reject(e); };
    response.once('drain', drain);
    response.once('close', close);
    response.once('error', error);
  });
}

function speech(value: Record<string, unknown>, pool?: VoicePool): VoiceRequest {
  if (value.model !== undefined && value.model !== 'default') throw new Error('Only the configured default model is loaded');
  if (value.response_format !== undefined && value.response_format !== 'pcm') throw new Error('response_format must be pcm (mono S16LE)');
  if (value.stream === false) throw new Error('This endpoint requires streaming PCM');
  if (value.speed !== undefined && value.speed !== 1) throw new Error('speed must be 1');
  const input: Record<string, unknown> = {};
  for (const key of ['text', 'emotion', 'pauseMs', 'segments']) {
    if (value[key] !== undefined) input[key] = value[key];
  }
  if (value.input !== undefined) input.text = value.input ?? value.text ?? null;
  validateSpeechInput(input);
  const generation = value.generation;
  if (generation !== undefined && (!generation || typeof generation !== 'object' || Array.isArray(generation))) throw new Error('generation must be an object');
  const params = (generation ?? value) as Record<string, unknown>;
  const request: VoiceRequest = { ...input, streaming: true };
  if (value.voice !== undefined && value.voice !== 'default') {
    if (!pool) throw new Error('Only the configured default voice is loaded');
    if (typeof value.voice !== 'string') throw new InvalidSpeechInput('voice must be a configured name');
    request.voice = value.voice;
  }
  if (value.language !== undefined) {
    if (typeof value.language !== 'string') throw new Error('language must be a string');
    request.language = value.language;
  }
  for (const [wire, key] of [['seed', 'seed'], ['top_k', 'topK'], ['top_p', 'topP'], ['temperature', 'temperature']] as const) {
    if (params[wire] !== undefined) {
      if (typeof params[wire] !== 'number') throw new Error(wire + ' must be a number');
      request[key] = params[wire] as number;
    }
  }
  return request;
}

function hasHealthInfo(s: SessionLike): s is SupervisedSession {
  return typeof (s as SupervisedSession).healthInfo === 'function';
}

function safeString(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (!trimmed || /[\\/]/.test(trimmed)) return null;
  return trimmed;
}

function safeStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === 'string' && item.length > 0 && !/[\\/]/.test(item));
}

function safeNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** The caller owns Session/SupervisedSession lifecycle. close() stops HTTP and cancels active/queued requests. */
export async function createLocalServer(session: Session | SupervisedSession | SessionLike, options: LocalServerOptions = {}) {
  const pool = session instanceof VoicePool ? session : undefined;
  const host = options.host ?? '127.0.0.1';
  const port = options.port ?? 9879;
  const busyPolicy: BusyPolicy = options.busyPolicy ?? 'reject';
  if (!['127.0.0.1', '::1', 'localhost'].includes(host)) throw new Error('Local service must bind to loopback');
  if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error('Invalid port');
  if (!['reject', 'queue', 'preempt'].includes(busyPolicy)) throw new Error('busyPolicy must be reject, queue, or preempt');
  const defaultQueueCapacity = busyPolicy === 'queue' ? 4 : 0;
  const queueCapacity = options.queueCapacity ?? defaultQueueCapacity;
  if (!Number.isInteger(queueCapacity) || queueCapacity < 0 || queueCapacity > 128) throw new Error('queueCapacity must be an integer in 0..128');
  if (busyPolicy !== 'queue' && options.queueCapacity !== undefined && options.queueCapacity !== 0) {
    throw new Error('queueCapacity is only supported when busyPolicy=queue');
  }
  const idleTimeoutMs = options.idleTimeoutMs ?? 60000;
  if (!Number.isInteger(idleTimeoutMs) || idleTimeoutMs < 100) throw new Error('idleTimeoutMs must be an integer >= 100');

  const startedAt = Date.now();
  let active: ActiveExecution | undefined;
  let slotReserved = false;
  let preemptGeneration = 0;
  let last: Metrics | undefined;
  let closing = false;
  let completedCount = 0;
  let cancelledCount = 0;
  let failedCount = 0;
  const waitQueue: QueuedWaiter[] = [];

  function releaseSlot() {
    while (waitQueue.length > 0) {
      const next = waitQueue.shift()!;
      next.cleanup();
      if (closing) {
        next.abort(503, 'Service closing');
        continue;
      }
      if (next.response.destroyed) {
        continue;
      }
      // Keep slotReserved = true and hand off directly to next waiter.
      next.grant();
      return;
    }
    slotReserved = false;
  }

  function enqueueWaiter(id: string, request: IncomingMessage, response: ServerResponse): Promise<boolean> {
    return new Promise<boolean>(resolve => {
      let settled = false;
      const onDisconnect = () => {
        if (settled) return;
        settled = true;
        const idx = waitQueue.indexOf(waiter);
        if (idx >= 0) waitQueue.splice(idx, 1);
        cleanup();
        resolve(false);
      };
      const cleanup = () => {
        response.off('close', onDisconnect);
        request.off('aborted', onDisconnect);
      };
      const waiter: QueuedWaiter = {
        id,
        response,
        cleanup,
        grant: () => {
          if (settled) return;
          settled = true;
          resolve(true);
        },
        abort: (status: number, error: string) => {
          if (settled) return;
          settled = true;
          cleanup();
          json(response, status, { error, request_id: id });
          resolve(false);
        },
      };
      response.once('close', onDisconnect);
      request.once('aborted', onDisconnect);
      waitQueue.push(waiter);
    });
  }

  const server = createServer((request, response) => {
    void (async () => {
      const localPort = request.socket.localPort;
      const hosts = ['127.0.0.1', 'localhost', '[::1]'].map(name => (localPort === 80 ? name : `${name}:${localPort}`));
      const authority = request.headers.host?.toLowerCase();
      const origin = request.headers.origin;
      if (!authority || !hosts.includes(authority) || (origin !== undefined && origin !== `http://${authority}`)) {
        json(response, 403, { error: 'Local requests only' });
        return;
      }

      const path = request.url?.split('?')[0];
      if (request.method === 'GET' && path === '/health') {
        const info = session.runtimeInfo ?? {};
        const tuning = info.autoTune as Record<string, unknown> | undefined;
        const supHealth: SupervisorHealthInfo | null = hasHealthInfo(session) ? session.healthInfo() : null;
        const status = closing ? 'closing' : (supHealth ? supHealth.status : session.status);
        const uptimeSeconds = supHealth ? supHealth.uptimeSeconds : Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
        json(response, status === 'ready' ? 200 : 503, {
          status,
          busy: !!active || slotReserved,
          busyPolicy,
          requestId: active?.id ?? null,
          model: 'default',
          ...(pool && { defaultVoice: pool.defaultVoice, loadedVoices: pool.loadedVoices }),
          queueDepth: waitQueue.length,
          queueCapacity,
          uptimeSeconds,
          restartCount: supHealth?.restartCount ?? 0,
          completedRequests: supHealth?.completedRequests ?? completedCount,
          cancelledRequests: supHealth?.cancelledRequests ?? cancelledCount,
          failedRequests: supHealth?.failedRequests ?? failedCount,
          lastRestartReason: supHealth?.lastRestartReason ?? null,
          backend: {
            runtime: 'python',
            device: info.device,
            igpuDevice: safeString(info.igpuDevice),
            g2pwDevice: info.g2pwDevice ?? null,
            bertDevice: info.bertDevice ?? null,
            accelerationRequested: info.accelerationRequested,
            trtModules: safeStringArray(info.trtModules),
            ggmlModules: safeStringArray(info.ggmlModules),
            ovModules: safeStringArray(info.ovModules),
            torchModules: safeStringArray(info.torchModules),
            ovSovitsDevice: safeString(info.ovSovitsDevice),
            ovSovitsPrecision: safeString(info.ovSovitsPrecision),
            ovBertPrecision: safeString(info.ovBertPrecision),
            ovThreads: safeNumber(info.ovThreads),
            gptPrefillDevice: safeString(info.gptPrefillDevice),
            fixedChunkFrames: safeNumber(info.fixedChunkFrames),
            dynamicScheduling: info.dynamicScheduling === true,
            ...(last?.profile?.playbackReports !== undefined && { lastPlayback: {
              reports: last.profile.playbackReports,
              startHoldMs: safeNumber(last.profile.startHoldMs),
              serializedBlocks: safeNumber(last.profile.serializedBlocks),
              earlyOverlap: safeNumber(last.profile.earlyOverlap),
            } }),
            ...(tuning && { autoTune: {
              mode: safeString(tuning.mode),
              status: safeString(tuning.status),
              elapsedMs: safeNumber(tuning.elapsedMs),
            } }),
            pipelineOverlap: typeof info.pipelineOverlap === 'boolean' ? info.pipelineOverlap : null,
            zeroTorch: typeof info.zeroTorch === 'boolean' ? info.zeroTorch : false,
            rssMiB: safeNumber(last?.rssMiB ?? info.rssMiB),
            lastAccelerationUsed: last?.accelerationUsed ?? null,
            lastFallbackReason: last?.fallbackReason ? 'Backend fallback' : null,
          },
        });
        return;
      }

      if (request.method === 'POST' && path === '/v1/audio/playback') {
        const { playback_id, buffered_ms } = await body(request);
        if (typeof playback_id !== 'string' || typeof buffered_ms !== 'number' ||
            !Number.isFinite(buffered_ms) || buffered_ms < 0 || buffered_ms > 60000) {
          throw new Error('Invalid playback feedback');
        }
        // A client may reuse a request_id after preemption. Only the current PCM
        // response has the token for this execution. Feedback never enters the queue.
        if (active?.playbackId !== playback_id) {
          response.writeHead(409).end();
          return;
        }
        active.stream.reportBufferedMs!(buffered_ms);
        response.writeHead(204).end();
        return;
      }

      if (request.method === 'POST' && path === '/v1/audio/cancel') {
        const value = await body(request);
        if (typeof value.request_id !== 'string') throw new Error('request_id is required');
        const current = active;
        let cancelled = false;
        if (current?.id === value.request_id) {
          cancelled = await session.cancel();
        } else {
          const idx = waitQueue.findIndex(w => w.id === value.request_id);
          if (idx >= 0) {
            const [removed] = waitQueue.splice(idx, 1);
            removed!.abort(409, 'Request cancelled');
            cancelled = true;
          }
        }
        json(response, 200, { request_id: value.request_id, cancelled });
        return;
      }

      if (request.method !== 'POST' || path !== '/v1/audio/speech') {
        json(response, 404, { error: 'Not found' });
        return;
      }
      if (closing) {
        json(response, 503, { error: 'Service closing' });
        return;
      }
      if (!pool && busyPolicy === 'reject' && (active || slotReserved)) {
        json(response, 409, { error: 'Model busy; no requests are queued' });
        return;
      }

      const value = await body(request);
      const input = speech(value, pool);
      pool?.validateInput(input);
      const id = value.request_id ?? randomUUID();
      if (typeof id !== 'string' || !/^[A-Za-z0-9_.:-]{1,128}$/.test(id)) throw new Error('Invalid request_id');

      if (closing || session.status !== 'ready') {
        json(response, 503, { error: 'Runtime unavailable' });
        return;
      }

      if (busyPolicy === 'reject') {
        if (active || slotReserved) {
          json(response, 409, { error: 'Model busy; no requests are queued' });
          return;
        }
        slotReserved = true;
      } else if (busyPolicy === 'queue') {
        if (active || slotReserved) {
          if (waitQueue.length >= queueCapacity) {
            json(response, 429, { error: 'Queue full; try again later' });
            return;
          }
          const granted = await enqueueWaiter(id, request, response);
          if (!granted) return;
          if (closing || response.destroyed || session.status !== 'ready') {
            releaseSlot();
            if (!response.destroyed) json(response, 503, { error: 'Runtime unavailable' });
            return;
          }
        } else {
          slotReserved = true;
        }
      } else {
        // Reject an unbound emotion before it can cancel a valid stream.
        if (!pool) session.validateInput?.(input);
        const myGen = ++preemptGeneration;
        while (active || slotReserved) {
          const current = active;
          if (current) {
            await session.cancel().catch(() => {});
            await current.done;
          } else {
            await new Promise(r => setImmediate(r));
          }
          if (closing || response.destroyed) return;
          if (myGen !== preemptGeneration) {
            json(response, 409, { error: 'Request preempted', request_id: id });
            return;
          }
        }
        if (closing || response.destroyed || session.status !== 'ready') {
          if (!response.destroyed) json(response, 503, { error: 'Runtime unavailable' });
          return;
        }
        slotReserved = true;
      }

      let stream: SynthesisStream;
      let resolveDone!: () => void;
      const done = new Promise<void>(r => { resolveDone = r; });
      try {
        stream = session.synthesizeStream(input);
      } catch (err) {
        resolveDone();
        releaseSlot();
        if (err instanceof InvalidSpeechInput) {
          json(response, 400, { error: err.message, request_id: id });
          return;
        }
        const cancelled = (err as Error).name === 'AbortError';
        if (cancelled) cancelledCount++;
        else failedCount++;
        const statusCode = session.status !== 'ready' ? 503 : cancelled ? 409 : 500;
        json(response, statusCode, { error: statusCode === 503 ? 'Runtime unavailable' : cancelled ? 'Request cancelled' : 'Synthesis failed', request_id: id });
        return;
      }

      const playbackId = stream.reportBufferedMs ? randomUUID() : undefined;
      const execution: ActiveExecution = { id, playbackId, stream, done, resolveDone };
      active = execution;
      let timedOut = false;
      let idleTimer: ReturnType<typeof setTimeout> | undefined;
      const resetIdleTimer = () => {
        if (idleTimer) clearTimeout(idleTimer);
        idleTimer = setTimeout(() => {
          timedOut = true;
          if (active === execution) void session.cancel();
        }, idleTimeoutMs);
      };
      const disconnected = () => {
        if (!response.writableEnded && active === execution) void session.cancel();
      };
      response.once('close', disconnected);
      resetIdleTimer();

      try {
        for await (const chunk of stream) {
          resetIdleTimer();
          if (!response.headersSent) {
            response.writeHead(200, {
              'content-type': 'audio/pcm',
              'cache-control': 'no-store',
              'x-request-id': id,
              ...(playbackId && { 'x-sovitskit-playback-id': playbackId }),
              'x-tts-request-id': String(chunk.requestId),
              'x-tts-sample-rate': String(chunk.sampleRate),
              'x-tts-sample-format': chunk.format,
              'x-tts-channels': String(chunk.channels),
            });
          }
          await write(response, chunk.pcm);
        }
        last = await stream.completed;
        completedCount++;
        response.end();
      } catch (error) {
        const cancelled = (error as Error).name === 'AbortError';
        if (timedOut) {
          failedCount++;
          if (!response.headersSent) json(response, 504, { error: 'Synthesis idle timeout', request_id: id });
          else response.destroy();
        } else if (cancelled) {
          cancelledCount++;
          if (!response.headersSent) json(response, 409, { error: 'Request cancelled', request_id: id });
          else response.destroy();
        } else {
          failedCount++;
          if (!response.headersSent) json(response, 500, { error: 'Synthesis failed', request_id: id });
          else response.destroy();
        }
      } finally {
        if (idleTimer) clearTimeout(idleTimer);
        response.off('close', disconnected);
        if (active === execution) active = undefined;
        resolveDone();
        releaseSlot();
      }
    })().catch(error => {
      if (!response.headersSent) json(response, 400, { error: error instanceof InvalidSpeechInput ? error.message : 'Invalid request' });
      else response.destroy();
    });
  });

  // Disable fixed total request timeout so long multi-sentence TTS streams survive; rely on per-chunk idle watchdog.
  server.headersTimeout = 10000;
  server.requestTimeout = 0;
  server.keepAliveTimeout = 5000;

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host === 'localhost' ? '127.0.0.1' : host, () => {
      server.off('error', reject);
      resolve();
    });
  });
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('Missing server address');
  let closed: Promise<void> | undefined;
  return {
    server,
    url: `http://${host === '::1' ? '[::1]' : host}:${address.port}`,
    close() {
      if (closed) return closed;
      closing = true;
      closed = (async () => {
        while (waitQueue.length > 0) {
          const waiter = waitQueue.shift()!;
          waiter.abort(503, 'Service closing');
        }
        const stopped = new Promise<void>((resolve, reject) => server.close(e => (e ? reject(e) : resolve())));
        if (active) {
          await session.cancel().catch(() => {});
          await active?.stream.return?.().catch(() => {});
        }
        server.closeAllConnections();
        await stopped;
      })();
      return closed;
    },
  };
}
