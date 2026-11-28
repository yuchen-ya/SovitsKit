"""MIT. Pure-CPU tests for the zero-dependency idempotent upstream patch applier."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPLIER_PATH = ROOT / "scripts" / "apply-upstream-patch.py"
PATCH_PATH = ROOT / "patches" / "gpt-sovits-e91506f1.patch"

_spec = importlib.util.spec_from_file_location("apply_upstream_patch", APPLIER_PATH)
applier = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(applier)


class TestUpstreamPatchApplier(unittest.TestCase):
    def test_synthetic_fresh_apply_idempotency_and_crlf_preservation(self):
        patch_text = (
            "--- a/pkg/demo.py\n"
            "+++ b/pkg/demo.py\n"
            "@@ -1,4 +1,5 @@\n"
            " def greet(name):\n"
            "-    return 'hi ' + name\n"
            "+    # SovitsKit optimization\n"
            "+    return f'hello {name}'\n"
            " \n"
            " VALUE = 1\n"
        )
        for newline in ("\n", "\r\n"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                patch_file = root / "test.patch"
                patch_file.write_text(patch_text, encoding="utf-8", newline="\n")
                src = root / "source"
                target = src / "pkg" / "demo.py"
                target.parent.mkdir(parents=True)
                original = f"def greet(name):{newline}    return 'hi ' + name{newline}{newline}VALUE = 1{newline}"
                target.write_bytes(original.encode("utf-8"))

                # --check should not modify disk
                dry = applier.apply_patch(src, patch_file, check_only=True)
                self.assertEqual(dry["applied"], ["pkg/demo.py"])
                self.assertEqual(target.read_bytes(), original.encode("utf-8"))

                # First real apply
                first = applier.apply_patch(src, patch_file)
                self.assertEqual(first["applied"], ["pkg/demo.py"])
                self.assertEqual(first["alreadyApplied"], [])
                expected = (
                    f"def greet(name):{newline}"
                    f"    # SovitsKit optimization{newline}"
                    f"    return f'hello {{name}}'{newline}"
                    f"{newline}"
                    f"VALUE = 1{newline}"
                )
                self.assertEqual(target.read_bytes(), expected.encode("utf-8"))

                # Second apply must be idempotent no-op
                second = applier.apply_patch(src, patch_file)
                self.assertEqual(second["applied"], [])
                self.assertEqual(second["alreadyApplied"], ["pkg/demo.py"])
                self.assertEqual(target.read_bytes(), expected.encode("utf-8"))

    def test_atomic_refusal_on_mismatched_second_file(self):
        patch_text = (
            "--- a/a.py\n"
            "+++ b/a.py\n"
            "@@ -1,1 +1,1 @@\n"
            "-x = 1\n"
            "+x = 2\n"
            "--- a/b.py\n"
            "+++ b/b.py\n"
            "@@ -1,1 +1,1 @@\n"
            "-y = 1\n"
            "+y = 2\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patch_file = root / "two.patch"
            patch_file.write_text(patch_text, encoding="utf-8", newline="\n")
            src = root / "source"
            src.mkdir()
            (src / "a.py").write_text("x = 1\n", encoding="utf-8")
            (src / "b.py").write_text("y = 999\n", encoding="utf-8")

            with self.assertRaises(applier.PatchError):
                applier.apply_patch(src, patch_file)
            # Atomic validation: a.py must remain untouched
            self.assertEqual((src / "a.py").read_text(encoding="utf-8"), "x = 1\n")

    def test_shipped_patch_parses_and_roundtrips_cleanly(self):
        self.assertTrue(PATCH_PATH.is_file(), "Shipped upstream patch is missing")
        parsed = applier.parse_unified_diff(PATCH_PATH.read_text(encoding="utf-8"))
        paths = [fp.path for fp in parsed]
        self.assertEqual(
            paths,
            [
                "GPT_SoVITS/AR/models/t2s_model.py",
                "GPT_SoVITS/AR/models/utils.py",
                "GPT_SoVITS/module/models.py",
                "GPT_SoVITS/text/g2pw/onnx_api.py",
                "GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py",
                "GPT_SoVITS/TTS_infer_pack/TTS.py",
            ],
        )

    def test_shipped_patch_idempotent_on_local_prepared_source(self):
        local_source = ROOT / ".sovitskit" / "runtimes" / "gpt-sovits" / "source"
        if not local_source.is_dir():
            self.skipTest("Prepared local GPT-SoVITS source not present")
        # Local prepared source already has the patch applied; --check must see all 6 as alreadyApplied
        result = applier.apply_patch(local_source, PATCH_PATH, check_only=True)
        self.assertEqual(result["applied"], [])
        self.assertEqual(len(result["alreadyApplied"]), 6)


if __name__ == "__main__":
    unittest.main()
