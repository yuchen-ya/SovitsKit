import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { pythonEnvironment } from './config.js';
import type { PcmChunk } from './pcm-stream.js';

export interface WasapiOptions {
  /** Python environment with requirements/playback.txt installed. */
  python: string;
  /** Per-player gain in [0, 1]. Does not change system volume. */
  volume?: number;
}

export interface PlaybackResult {
  sampleRate: number;
  deviceRate: number;
  playedFrames: number;
  underruns: number;
  /** From play() to the first DAC receipt, including any opening time. */
  startMs: number;
}

export type PlaybackSource = AsyncIterable<Pick<PcmChunk, 'sampleRate'|'pcm'>> & {
  reportBufferedMs?(ms: number): void | Promise<void>;
};

const workerPath = fileURLToPath(new URL('../python/wasapi_player.py', import.meta.url));

function word(value: number) {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(value);
  return b;
}

class Output {
  readonly child;
  readonly lines;
  readonly exited;
  readonly ready;

  constructor({python, volume = 1}: WasapiOptions) {
    this.child = spawn(python, ['-I', '-B', '-u', workerPath, String(volume)], {
      windowsHide: true, env: pythonEnvironment({ OPENBLAS_NUM_THREADS: '1', OMP_NUM_THREADS: '1' }),
    });
    this.child.stderr.resume();
    // Write errors reach the per-write callback. The close event also covers
    // a missing executable and unblocks a pending receipt.
    this.child.stdin.on('error', () => {});
    this.lines = createInterface({input:this.child.stdout})[Symbol.asyncIterator]();
    this.exited = new Promise<void>(resolve => this.child.once('close', () => resolve()));
    this.ready = new Promise<number>((resolve, reject) => {
      this.child.once('error', () => reject(new Error('Could not start WASAPI player Python')));
      this.read().then(event => {
        if (event.event !== 'ready' || !Number.isInteger(event.deviceRate)) reject(new Error('Invalid WASAPI greeting'));
        else resolve(event.deviceRate);
      }, reject);
    });
  }

  async read() {
    const {done, value} = await this.lines.next();
    if (done) throw new Error('WASAPI player stopped before confirming playback');
    const event = JSON.parse(value);
    if (event.event === 'error') {
      if (event.code === 'Dependencies') throw new Error('Install requirements/playback.txt in the WASAPI player Python environment');
      throw new Error('WASAPI playback failed (' + event.code + ')');
    }
    return event;
  }

  write(packet: Buffer) {
    return new Promise<void>((resolve, reject) => this.child.stdin.write(packet,
      error => error ? reject(error) : resolve()));
  }

  async stop() {
    this.child.kill();
    await this.exited;
  }
}

/** One reusable Windows output. A voice stream and a device drain form one play operation. */
export class WasapiPlayer {
  private output?: Output;
  private active = false;
  private closed = false;

  constructor(private readonly options: WasapiOptions) {
    const {python, volume = 1} = options;
    if (!python || !Number.isFinite(volume) || volume < 0 || volume > 1) throw new Error('Expected player Python and volume in [0, 1]');
  }

  /** Preload audio libraries without holding the sound device. */
  async open(): Promise<void> {
    if (this.closed) throw new Error('WASAPI player is closed');
    this.output ??= new Output(this.options);
    await this.output.ready;
  }

  async play(source: PlaybackSource, options: {signal?: AbortSignal; onStarted?: () => void} = {}): Promise<PlaybackResult> {
    if (this.closed || this.active) throw new Error('WASAPI player is closed or already playing');
    const start = performance.now();
    const {signal} = options;
    const iterator = source[Symbol.asyncIterator]();
    this.active = true;
    const out = this.output ??= new Output(this.options);
    const abort = () => { out.child.kill(); };
    signal?.addEventListener('abort', abort, {once:true});
    let rate = 0, frames = 0;
    const feed = async () => {
      for (;;) {
        const item = await iterator.next();
        if (item.done) break;
        const {pcm, sampleRate} = item.value;
        if (!Number.isInteger(sampleRate) || sampleRate < 8000 || sampleRate > 192000 ||
            (rate && rate !== sampleRate) || !Buffer.isBuffer(pcm) || !pcm.length || pcm.length % 2) {
          throw new Error('Expected mono PCM16 with a constant sample rate');
        }
        if (!rate) {
          rate = sampleRate;
          await out.write(word(rate));
        }
        for (let i = 0; i < pcm.length; i += 32768) {
          const part = pcm.subarray(i, i + 32768);
          await out.write(Buffer.concat([word(part.length), part]));
        }
        frames += pcm.length / 2;
      }
      if (!frames) throw new Error('No PCM to play');
      await out.write(word(0));
    };
    const receipts = async () => {
      let startMs: number | undefined;
      for (;;) {
        const event = await out.read();
        signal?.throwIfAborted();
        if (event.event === 'buffer') {
          await source.reportBufferedMs?.(event.ms);
        } else if (event.event === 'started') {
          startMs = performance.now() - start;
          options.onStarted?.();
        } else if (event.event === 'ended' && startMs !== undefined && event.frames === frames) {
          return {startMs, playedFrames: frames, sampleRate: rate, deviceRate: await out.ready, underruns: event.underruns as number};
        } else {
          throw new Error('Invalid WASAPI playback receipt');
        }
      }
    };
    try {
      await out.ready;
      signal?.throwIfAborted();
      const [, result] = await Promise.all([feed(), receipts()]);
      return result;
    } catch (error) {
      this.output = undefined;
      await Promise.allSettled([out.stop(), iterator.return?.()]);
      signal?.throwIfAborted();
      throw error;
    } finally {
      signal?.removeEventListener('abort', abort);
      this.active = false;
    }
  }

  async close() {
    this.closed = true;
    if (this.output) await this.output.stop();
  }
}
