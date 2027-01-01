"""Native scheduling policy and per-machine reuse without loading a real GPU."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import igpu_tuning as tuning
import vulkan_igpu


class TuningTests(unittest.TestCase):
    def test_realtime_first_then_preference(self):
        def trial(ms, cpu, rtf=0.5, underrun=False, threads=4):
            return dict(settings=dict(ovThreads=threads), firstPcmMs=ms, cpuPerAudioSecond=cpu,
                        rtf=rtf, underrun=underrun)

        lean = trial(430, 0.2)
        middle = trial(240, 0.3)
        fast = trial(180, 0.6)
        broken = [trial(80, 0.1, underrun=True), trial(90, 0.11, rtf=1.2)]
        profiles, stable = tuning.select_profiles([lean, middle, fast, *broken])
        self.assertTrue(stable)
        self.assertEqual(profiles, dict(eco=lean, balanced=middle, latency=fast))
        narrow = trial(450, 0.205, threads=2)
        self.assertEqual(tuning.select_profiles([lean, narrow])[0]["eco"], narrow)
        _, stable = tuning.select_profiles(broken)
        self.assertFalse(stable)

    def test_explicit_block_size_and_limited_cpu(self):
        plans = list(tuning.candidates(dict(threads=8, fixedChunkFrames=21), 2, False, False))
        self.assertEqual(plans, [dict(ggmlDevice="igpu", ovThreads=2, gptPrefillDevice="igpu",
                                      ovSovitsDevice="cpu", fixedChunkFrames=21)])

    def test_discrete_only_vulkan_host_fails_before_loading_a_backend(self):
        class DiscreteOnly:
            def vkCreateInstance(self, *_):
                return 0

            def vkDestroyInstance(self, *_):
                pass

            def vkEnumeratePhysicalDevices(self, instance, count, adapters):
                count._obj.value = 1
                return 0

            def vkGetPhysicalDeviceProperties(self, adapter, props):
                props._obj.deviceType = 2  # VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                props._obj.vendorID = 0x1002

        with patch.object(vulkan_igpu.ct, "WinDLL", return_value=DiscreteOnly(), create=True):
            with self.assertRaisesRegex(RuntimeError, "No integrated Vulkan"):
                vulkan_igpu.restrict_to_igpu()

    def test_acoustic_gpu_requires_confirmed_integrated_type(self):
        class Core:
            available_devices = ["CPU", "GPU.0"]

            def get_property(self, device, key):
                return {"FULL_DEVICE_NAME": "Intel Iris Xe", "DEVICE_TYPE": self.kind}[key]

        core = Core()
        for core.kind in ("Type.DISCRETE", "UNKNOWN"):
            self.assertIsNone(tuning._acoustic_gpu(core, {"vendor": 0x8086}))
        core.kind = "Type.INTEGRATED"
        self.assertEqual(tuning._acoustic_gpu(core, {"vendor": 0x8086}), "Intel Iris Xe")

    def test_profiles_survive_restart_but_not_driver_model_or_unsafe_cache_changes(self):
        try:
            import openvino
            import psutil
        except ImportError:
            self.skipTest("Native runtime dependencies required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for filename in ("manifest.json", "reference_native.npz", "ggml-vulkan.dll", "bridge.dll"):
                (root / filename).touch()
            config = dict(threads=4, stateDir=tmp, ovFrontendDirectory=tmp, ovSovitsDirectory=tmp,
                          referenceNativePath=tmp)
            adapter = dict(vendor=0x1002, driver=1)
            ar = SimpleNamespace(directory=root, using_flash_attn=True,
                                 manifest=dict(formatVersion=1, weightsSha256="voice1", auxSha256="aux"))
            core = SimpleNamespace(get_property=lambda *args: "CPU")

            def run():
                return tuning.calibrate(config, core, ar, None, adapter, None)

            def measure(config, core, ar, ref, synthesize, plans):
                # This legacy bundle has no CPU prefill. All candidates must use the iGPU.
                self.assertTrue(all(p["gptPrefillDevice"] == "igpu" for p in plans))
                return [dict(settings=plans[0], firstPcmMs=400, cpuPerAudioSecond=0.2, rtf=0.4, underrun=False),
                        dict(settings=plans[1], firstPcmMs=200, cpuPerAudioSecond=0.4, rtf=0.3, underrun=False)], []

            with patch("ggml_gpt.resolve_ggml_paths", return_value=(root / "bridge.dll", root)), \
                    patch.object(tuning, "benchmark", side_effect=measure) as bench:
                first = run()
                self.assertEqual((first["status"], first["mode"]), ("measured", "eco"))
                config["autoTune"] = "latency"
                hit = run()
                self.assertEqual(hit["status"], "cached")
                self.assertNotEqual(first["selected"], hit["selected"])
                self.assertEqual(bench.call_count, 1)
                path = Path(first["path"])
                report = json.loads(path.read_text(encoding="utf8"))
                report["profiles"]["latency"]["ggmlDevice"] = "cpu"
                path.write_text(json.dumps(report), encoding="utf8")
                self.assertEqual(run()["selected"]["ggmlDevice"], "igpu")
                path.write_text("{", encoding="utf8")
                self.assertEqual(run()["status"], "measured")
                adapter["driver"] += 1
                self.assertNotEqual(run()["path"], hit["path"])
                ar.manifest["weightsSha256"] = "voice2"
                self.assertEqual(run()["status"], "measured")
                self.assertEqual(bench.call_count, 5)


if __name__ == "__main__":
    unittest.main()
