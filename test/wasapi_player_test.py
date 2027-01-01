"""Exercise the actual output clock with synthetic callback times and no audio device."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from wasapi_player import Playout


class DeviceCallbacks(unittest.TestCase):
    def test_dac_receipts_exclude_padding_and_only_count_a_gap_on_resume(self):
        state = Playout(48000, 2)
        state.pcm.extend(b"\x01" * (600 * 8))
        first = state.take(480, 10, 4, 4)
        last = state.take(480, 10.01, 0, 4)
        self.assertEqual(first, b"\x01" * (480 * 8))
        self.assertEqual(last, b"\x01" * (120 * 8) + bytes(360 * 8))
        self.assertEqual(state.clock.advance(9.99), 0)
        self.assertEqual(state.clock.advance(10.02), 600)
        self.assertEqual(state.underruns, 0)
        state.pcm.extend(bytes(480 * 8))
        state.take(480, 10.03, 0, 4)
        self.assertEqual(state.underruns, 1)
        self.assertEqual(state.clock.advance(10.05), 1080)

    def test_output_underflow_after_real_audio_is_a_device_error(self):
        state = Playout(48000, 1)
        state.pcm.extend(bytes(960 * 4))
        state.take(480, 10, 0, 4)
        self.assertEqual(state.take(480, 10.01, 4, 4), b"")
        self.assertEqual(state.failure, "OutputUnderflow")
        self.assertEqual(state.clock.advance(11), 480)


if __name__ == "__main__":
    unittest.main()
