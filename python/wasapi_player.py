"""Output-only WASAPI shared-mode player. Binary mono S16LE in, JSON receipts out."""
import collections
import json
import math
import queue
import struct
import sys
import threading
import time
from contextlib import closing


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


class PlaybackClock:
    """Only count real audio whose PortAudio DAC time has passed, never padding."""

    def __init__(self, rate):
        self.rate = rate
        self.pending = collections.deque()
        self.scheduled = 0
        self.finished = 0

    def schedule(self, start, frames):
        if not math.isfinite(start) or start <= 0:
            raise ValueError("Invalid DAC clock")
        self.pending.append((start, frames))
        self.scheduled += frames

    def advance(self, now):
        while self.pending:
            start, count = self.pending[0]
            if now < start + count / self.rate:
                return self.finished + max(0, int((now - start) * self.rate))
            self.finished += count
            self.pending.popleft()
        return self.finished


class Playout:
    def __init__(self, rate, channels):
        self.clock = PlaybackClock(rate)
        self.width = 4 * channels
        self.pcm = bytearray()
        self.lock = threading.Lock()
        self.failure = None
        self.short = False
        self.underruns = 0

    def take(self, frames, dac_time, status, underflow):
        if status and not (status == underflow and not self.clock.scheduled):
            self.failure = "OutputUnderflow" if status == underflow else "DeviceError"
            return b""
        size = frames * self.width
        data = bytes(self.pcm[:size])
        if data:
            del self.pcm[:size]
            if self.short:
                self.underruns += 1
            self.clock.schedule(dac_time, len(data) // self.width)
        self.short = self.clock.scheduled > 0 and len(data) < size
        return data.ljust(size, b"\0")


def read_input(inbox):
    # A rate followed by length-prefixed PCM packets. Zero ends one phrase.
    src = sys.stdin.buffer
    try:
        while True:
            header = src.read(4)
            if not header:
                inbox.put(None)
                return
            rate, = struct.unpack("<I", header)
            if not 8000 <= rate <= 192000:
                raise ValueError("Invalid rate")
            inbox.put(rate)
            while True:
                size, = struct.unpack("<I", src.read(4))
                if size > 32768 or size % 2:
                    raise ValueError("Invalid PCM size")
                data = src.read(size)
                if len(data) != size:
                    raise ValueError("Short PCM")
                inbox.put(data)
                if not size:
                    break
    except (ValueError, struct.error, OSError) as exc:
        inbox.put(exc)


def endpoint(audio, pa):
    host = audio.get_host_api_info_by_type(pa.paWASAPI)
    index = host["defaultOutputDevice"]
    if index < 0:
        raise OSError("No default WASAPI output")
    info = audio.get_device_info_by_index(index)
    rate = int(info["defaultSampleRate"])
    for channels in (1, 2):
        try:
            audio.is_format_supported(rate, output_device=index, output_channels=channels,
                                      output_format=pa.paFloat32)
        except ValueError:
            continue
        return index, rate, channels
    raise OSError("No shared WASAPI format")


def play(stream, state, source_rate, inbox, volume, np, soxr):
    rate = state.clock.rate
    converter = soxr.ResampleStream(source_rate, rate, 1, dtype="float32", quality="HQ") if rate != source_rate else None
    source_frames = 0
    started = eof = False
    next_report = last_buffer = 0
    while True:
        now = stream.get_time()
        with state.lock:
            if state.failure:
                emit("error", code=state.failure)
                return False
            played = state.clock.advance(now)
            queued = len(state.pcm) // state.width
            remaining = queued + state.clock.scheduled - played
        if not stream.is_active():
            emit("error", code="DeviceStopped")
            return False
        if not started and played:
            emit("started")
            started = True
        if eof and not remaining:
            expected = (source_frames * rate + source_rate // 2) // source_rate
            if not started or played != expected:
                raise ValueError("Incomplete output")
            emit("ended", frames=source_frames, underruns=state.underruns)
            return True
        if not eof and source_frames and (now >= next_report or (last_buffer and not remaining)):
            emit("buffer", ms=remaining * 1000 / rate)
            next_report = now + 0.125
            last_buffer = remaining
        if eof or queued >= rate * 2:
            time.sleep(0.005)
            continue
        try:
            packet = inbox.get(timeout=0.005)
        except queue.Empty:
            continue
        if isinstance(packet, Exception):
            raise packet
        eof = not packet
        source_frames += len(packet) // 2
        samples = np.frombuffer(packet, dtype="<i2").astype(np.float32)
        samples *= volume / 32768
        if converter is not None:
            samples = converter.resample_chunk(samples, last=eof)
        if state.width == 8:
            samples = np.repeat(samples, 2)
        with state.lock:
            state.pcm.extend(samples.tobytes())


def serve(volume):
    import numpy as np
    import pyaudio as pa
    import soxr

    inbox = queue.Queue(maxsize=1)
    threading.Thread(target=read_input, args=(inbox,), daemon=True).start()
    audio = pa.PyAudio()
    try:
        index, rate, channels = endpoint(audio, pa)
        emit("ready", deviceRate=rate, channels=channels)

        def callback(_input, frames, timing, status):
            current = state
            with current.lock:
                try:
                    data = current.take(frames, timing["output_buffer_dac_time"], status, pa.paOutputUnderflow)
                except ValueError:
                    current.failure = "InvalidClock"
                    data = b""
                return (data, pa.paAbort if current.failure else pa.paContinue)

        while True:
            source_rate = inbox.get()
            if source_rate is None:
                return
            if isinstance(source_rate, Exception):
                raise source_rate
            state = Playout(rate, channels)
            with closing(audio.open(format=pa.paFloat32, channels=channels, rate=rate, output=True,
                                    output_device_index=index, frames_per_buffer=rate // 100,
                                    stream_callback=callback)) as stream:
                while play(stream, state, source_rate, inbox, volume, np, soxr):
                    try:
                        source_rate = inbox.get(timeout=1.5)
                    except queue.Empty:
                        break  # Release the endpoint during idle periods.
                    if source_rate is None:
                        return
                    if isinstance(source_rate, Exception):
                        raise source_rate
                    state = Playout(rate, channels)
                else:
                    return
    finally:
        audio.terminate()


if __name__ == "__main__":
    try:
        serve(float(sys.argv[1]))
    except ImportError:
        emit("error", code="Dependencies")
        sys.exit(1)
    except (OSError, ValueError, struct.error):
        emit("error", code="DeviceError")
        sys.exit(1)
