"""Native worker regressions, without loading models or opening an audio device."""
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import ov_frontend
import worker_igpu_native as worker

try:
    import numpy as np
except ImportError:
    np = None


class SegmentsTest(unittest.TestCase):
    def prepare(self, request):
        # The real cut5 splitter is independent of the OpenVINO model state.
        frontend = object.__new__(ov_frontend.OvTextFrontend)
        return worker.prepare_sentences(request, frontend, "en", "base", {"happy": "bright"})

    def test_cut5_keeps_internal_pause_and_resets_reference(self):
        first = {"text": "Good morning!How are you?", "emotion": "happy", "pauseMs": 0}
        second = {"text": "Hello there"}
        expected = [("Good morning!", "bright", 300), ("How are you?", "bright", 0)]
        self.assertEqual(self.prepare(first), expected)
        self.assertEqual(self.prepare({"segments": [first, second]}), expected + [("Hello there.", "base", 300)])
        self.assertEqual(self.prepare(second), [("Hello there.", "base", 300)])

    def test_invalid_segment_cannot_select_a_file_or_override_the_request(self):
        for request in (
            {"segments": [{"text": "Hello", "emotion": "other.npz"}]},
            {"segments": [{"text": "Hello"}], "pauseMs": 30},
            {"text": "Hello", "pauseMs": True},
            {"text": "Hello", "pauseMs": 10001},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.prepare(request)


class TokenAudio:
    """Render each token as a 5 ms constant so missing chunks are audible in the data."""
    sampling_rate = 32000
    upsample_rate = 160

    def __init__(self, chunks=1):
        self.chunks = chunks
        self.generated = threading.Event()

    def generate_streaming(self, *args, chunk_length=16, fixed_length_chunk=False, **kwargs):
        for i in range(self.chunks):
            tokens = np.full((1, chunk_length), 100 + i)
            if fixed_length_chunk and i == 0:
                tokens[:, :12] = 0
            yield tokens, i == self.chunks - 1
        self.generated.set()

    def decode_streaming(self, tokens, *args, result_length, **kwargs):
        audio = np.repeat(tokens.ravel()[-(result_length or tokens.size):], self.upsample_rate)
        return audio, None, None

    def sola_merge(self, previous, current, overlap):
        return np.concatenate((previous[:-overlap], current))

    def audio_to_pcm16(self, audio):
        return audio.astype(np.int16)

    def synthesize(self, **kwargs):
        return worker.synthesize_sentence_streaming(
            ar_runner=self, sovits=self, all_phones=None, all_bert=None, sentence_phones=None,
            prompt_semantic=None, ge=None, ge512=None, seed=9001, top_k=5, top_p=0.8, temperature=0.7,
            **kwargs,
        )


@unittest.skipIf(np is None, "NumPy required for PCM checks")
class StreamTest(unittest.TestCase):
    def test_progressive_stream_keeps_sola_overlap_through_stride_changes(self):
        model = TokenAudio(chunks=13)
        model.last_prefill_ms = 0
        stream = model.synthesize(
            pipeline_overlap=True, progressive=True, fast_first_clause=True,
            fragment_interval=0, fixed_chunk_frames=18, playback=worker.Playback(urgent=False),
        )
        pcm = np.concatenate([audio for _, audio in stream])
        expected = np.repeat([0, *range(101, 113)], 6 * model.upsample_rate)
        np.testing.assert_array_equal(pcm, expected)

    def test_progressive_blocks_preserve_exact_eos_and_partial_tail(self):
        for stride in (18, 24):
            for length in (6, 12, 21, 36, 72, 89):
                source = np.arange(length).reshape(1, -1)
                chunks = [(source[:, i:i + 6], i + 6 > length) for i in range(0, length, 6)]
                if length % 6 == 0:
                    chunks.append((None, True))
                blocks = list(worker.startup_blocks(chunks, stride))
                self.assertEqual([end for _, end in blocks], [False] * (len(blocks) - 1) + [True])
                tokens = [data for data, _ in blocks if data is not None]
                np.testing.assert_array_equal(np.concatenate(tokens, axis=-1), source)
                if length >= 72:
                    self.assertEqual([t.size for t in tokens[:4]], [6, 6, 12, stride])

    def test_short_first_block_still_covers_the_following_render(self):
        pcm = np.repeat([0, 100], [135 * 32, 25 * 32]).astype(np.int16)
        trimmed = worker.trim_quiet_lead(pcm, 32000, keep_ms=125)
        np.testing.assert_array_equal(trimmed, pcm[-125 * 32:])

    def test_playback_feedback_releases_lookahead_and_preserves_all_samples(self):
        # The second block starts with ample buffer. The renderer then reports
        # a nearly empty player and must not wait for render completion.
        clock = worker.Playback(urgent=True)
        next_block = threading.Event()

        class ChangingLoad(TokenAudio):
            def generate_streaming(inner, *args, **kwargs):
                for index, item in enumerate(super(ChangingLoad, inner).generate_streaming(*args, **kwargs)):
                    if index == 2:
                        next_block.set()
                    yield item

            def decode_streaming(inner, tokens, *args, **kwargs):
                if tokens.size == 32:
                    self.assertFalse(next_block.is_set())
                    clock.report(150)
                    self.assertTrue(next_block.wait(2))
                return super(ChangingLoad, inner).decode_streaming(tokens, *args, **kwargs)

        clock.report(2000)
        stats = {}
        audio = np.concatenate([pcm for _, pcm in ChangingLoad(chunks=5).synthesize(
            playback=clock, defer_overlap_after_first_chunk=True, profile=stats, fragment_interval=0)])
        self.assertEqual(stats["earlyOverlap"], 1)
        self.assertEqual(stats["serializedBlocks"], 1)
        np.testing.assert_array_equal(audio, np.repeat(np.arange(100, 105), 16 * 160))

    def test_exact_pause_in_both_output_modes(self):
        for streaming in (False, True):
            for ms in (0, 1001, 10000):
                with self.subTest(streaming=streaming, ms=ms):
                    stream = TokenAudio().synthesize(streaming=streaming, fragment_interval=ms / 1000)
                    pcm = np.concatenate([audio for _, audio in stream])
                    np.testing.assert_array_equal(pcm, np.repeat([100, 0], [16 * 160, ms * 32]))

    def test_fast_mode_retains_30_ms_before_onset_and_all_voiced_frames(self):
        for overlap in (False, True):
            stream = TokenAudio().synthesize(pipeline_overlap=overlap, fast_first_clause=True, fragment_interval=0)
            pcm = np.concatenate([audio for _, audio in stream])
            np.testing.assert_array_equal(pcm, np.repeat([0, 100], [6 * 160, 9 * 160]))

    def test_fixed_blocks_preserve_overlap_and_fast_lead_trim(self):
        for fast in (False, True):
            stream = TokenAudio(chunks=2).synthesize(
                fixed_chunk_frames=16, fast_first_clause=fast, fragment_interval=0,
            )
            first, last = [audio for _, audio in stream]
            lead = 6 if fast else 12
            self.assertEqual(first.size, (lead + 2) * 160)
            expected = np.repeat([0, 100, 101], [lead * 160, 4 * 160, 16 * 160])
            np.testing.assert_array_equal(np.concatenate([first, last]), expected)

    def test_fixed_block_length_does_not_split_non_streaming_speech(self):
        stream = TokenAudio().synthesize(streaming=False, fixed_chunk_frames=10, fragment_interval=0)
        (audio,) = [pcm for _, pcm in stream]
        np.testing.assert_array_equal(audio, np.full(16 * 160, 100))

    def test_slow_consumer_does_not_lose_chunks_at_eof(self):
        model = TokenAudio(chunks=5)
        stream = model.synthesize(fragment_interval=0)
        _, first = next(stream)
        self.assertTrue(model.generated.wait(2))
        time.sleep(0.1)  # Leave the queue full for longer than its 50 ms put timeout.
        pcm = np.concatenate([first, *(audio for _, audio in stream)])
        np.testing.assert_array_equal(pcm, np.repeat(np.arange(100, 105), 16 * 160))

    def test_cancel_with_full_queue_then_retry(self):
        cancelled = threading.Event()

        def check_cancel():
            if cancelled.is_set():
                raise worker.RequestCancelled()

        model = TokenAudio(chunks=5)
        stream = model.synthesize(check_cancel=check_cancel)
        next(stream)
        self.assertTrue(model.generated.wait(2))
        cancelled.set()
        with self.assertRaises(worker.RequestCancelled):
            next(stream)
        cancelled.clear()
        retry = model.synthesize(check_cancel=check_cancel, fragment_interval=0)
        self.assertEqual(sum(audio.size for _, audio in retry), 5 * 16 * 160)


if __name__ == "__main__":
    unittest.main()
