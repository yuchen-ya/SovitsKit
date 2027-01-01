// MIT. Bounded consumer queue; each decoded Buffer belongs to the consumer.
import type { Metrics } from './index.js';

export interface PcmChunk {
  requestId: number;
  format: 's16le';
  channels: 1;
  sampleRate: number;
  pcm: Buffer;
}
export interface SynthesisStream extends AsyncIterableIterator<PcmChunk> {
  readonly requestId: number;
  readonly completed: Promise<Metrics>;
  /** Remaining queued audio after accepting the latest PCM block, in ms. */
  reportBufferedMs?(milliseconds: number): void;
}

export function pcmStream(requestId: number, completed: Promise<Metrics>, cancel: () => Promise<boolean>) {
  const queue: PcmChunk[] = [];
  let ended = false, returned = false, error: Error | undefined;
  let reader: { resolve: (value: IteratorResult<PcmChunk>) => void; reject: (error: Error) => void } | undefined;
  let capacity: (() => void) | undefined;
  function discard() { queue.length = 0; capacity?.(); capacity = undefined; }
  const iterator: SynthesisStream = {
    requestId, completed,
    [Symbol.asyncIterator]() { return this; },
    async next() {
      if (returned) return { done: true, value: undefined };
      const value = queue.shift();
      if (value) { capacity?.(); capacity = undefined; return { done: false, value }; }
      if (error) throw error;
      if (ended) return { done: true, value: undefined };
      if (reader) throw new Error('Concurrent next() calls are not supported');
      return new Promise<IteratorResult<PcmChunk>>((resolve, reject) => { reader = { resolve, reject }; });
    },
    async return() {
      returned = true; discard();
      await cancel();
      await completed.catch(e => { if (e?.name !== 'AbortError') throw e; });
      reader?.resolve({ done: true, value: undefined }); reader = undefined;
      return { done: true, value: undefined };
    },
    async throw(reason?: unknown) { await this.return!(); throw reason; },
  };
  return {
    iterator, discard,
    async push(chunk: PcmChunk) {
      if (returned) return;
      if (reader) { const pending = reader; reader = undefined; pending.resolve({ done: false, value: chunk }); return; }
      queue.push(chunk);
      if (queue.length >= 2) await new Promise<void>(resolve => { capacity = resolve; });
    },
    end(reason?: Error) {
      ended = true; error = reason;
      if (reason) discard();
      if (reader) { const pending = reader; reader = undefined; if (reason) pending.reject(reason); else pending.resolve({ done: true, value: undefined }); }
    },
  };
}
