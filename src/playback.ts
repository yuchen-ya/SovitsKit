// Per-stream feedback in milliseconds. A single small reserve survives between
// requests on the same voice. All clocks are local to the SDK process.
const MAX_HOLD_MS = 450;
const LOW_MS = 80;

export class Playback {
  private deadline?: number;
  private minimum = Infinity;
  private gaps = 0;
  private reports = 0;
  private lastReportMs = -Infinity;
  private readyMs = 0;
  private heldMs = 0;
  private lowMs = LOW_MS;

  // Positive after a near miss. A negative value is spare time observed on
  // the preceding stream, before counting any artificial start hold.
  constructor(private reserveMs: number) {}

  get urgent() { return this.reserveMs >= LOW_MS; }

  startDelay(readyMs: number, durationMs: number, nextBlockMs?: number, cpuPercent = 0) {
    this.readyMs = readyMs;
    // Two small startup blocks run in parallel. A 40 ms cushion covers the
    // player without accumulating a long-block reserve on every short lead.
    if (nextBlockMs !== undefined) this.lowMs = 40;
    // A first block that took most of its own duration to produce leaves
    // little margin for the next one. Keep computing while delivery waits.
    if (nextBlockMs !== undefined) {
      // On a saturated machine the OS can stall either stage for an entire
      // block. Let the next two chunks (or EOF) release the bounded wait.
      if (cpuPercent >= 95) return MAX_HOLD_MS;
      // The next two renders consume 6 + 12 tokens. Reserve one more
      // render for jitter against the 240 ms supplied by the second block.
      // A previous fast request does not cancel a current cost spike.
      const risk = Math.max(nextBlockMs, 4 * nextBlockMs - 240) + this.lowMs - durationMs;
      return Math.min(MAX_HOLD_MS, Math.max(0, this.reserveMs, risk));
    }
    const spare = Math.max(0, -this.reserveMs);
    const risk = (readyMs - 0.65 * durationMs) * 1.6;
    return Math.min(MAX_HOLD_MS, Math.max(0, this.reserveMs, risk - spare));
  }

  deliver(now: number, durationMs: number) {
    if (this.deadline === undefined) {
      this.heldMs = now - this.readyMs;
    } else {
      const margin = this.deadline - now;
      this.minimum = Math.min(this.minimum, margin);
      if (margin < 0) this.gaps++;
    }
    this.deadline = Math.max(this.deadline ?? now, now) + durationMs;
    // Newly produced PCM may still be in transit to a bounded player. Keep
    // the estimate for lost feedback, but let recent device samples win.
    if (now - this.lastReportMs >= 375) return this.deadline - now;
  }

  report(now: number, bufferedMs: number) {
    if (!Number.isFinite(bufferedMs) || bufferedMs < 0) throw new RangeError('Expected a nonnegative playback buffer in ms');
    this.deadline = now + bufferedMs;
    this.lastReportMs = now;
    this.minimum = Math.min(this.minimum, bufferedMs);
    this.reports++;
  }

  nextReserve() {
    if (this.minimum < this.lowMs) return Math.min(MAX_HOLD_MS, this.heldMs + this.lowMs - this.minimum);
    if (Number.isFinite(this.minimum) && this.minimum > this.heldMs + this.lowMs) {
      return Math.max(-MAX_HOLD_MS, this.heldMs + this.lowMs - this.minimum);
    }
    return this.reserveMs >= LOW_MS ? Math.floor(this.reserveMs / 2) : 0;
  }

  metrics() {
    return {
      firstProducedMs: this.readyMs, startHoldMs: this.heldMs,
      playbackReports: this.reports, playbackUnderruns: this.gaps,
      ...(Number.isFinite(this.minimum) && { minPlaybackBufferMs: this.minimum }),
    };
  }
}
