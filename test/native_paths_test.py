"""CPU-only environment layout checks; no Torch, TensorRT or model imports."""
from pathlib import Path
import sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from native_paths import dll_directories

class NativePaths(unittest.TestCase):
 def test_venv_prefix_is_not_its_scripts_directory(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);venv=root/'venv';base=root/'base'
   expected=[venv/'Library/bin',venv/'Lib/site-packages/torch/lib',base/'Library/bin']
   for path in expected:path.mkdir(parents=True)
   (venv/'pyvenv.cfg').write_text('include-system-site-packages = true\n')
   (venv/'Scripts').mkdir()
   self.assertEqual(dll_directories(venv,base),[p.resolve() for p in expected])
 def test_standalone_prefix_deduplicates(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);path=root/'Library/bin';path.mkdir(parents=True)
   self.assertEqual(dll_directories(root,root),[path.resolve()])
 def test_missing_native_directories_are_not_fabricated(self):
  with tempfile.TemporaryDirectory() as tmp:self.assertEqual(dll_directories(Path(tmp)/'missing',Path(tmp)/'also-missing'),[])
 def test_isolated_venv_cannot_borrow_base_native_dependencies(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);venv=root/'venv';base=root/'base';own=venv/'Library/bin';own.mkdir(parents=True);(base/'Library/bin').mkdir(parents=True)
   (venv/'pyvenv.cfg').write_text('include-system-site-packages = false\n')
   self.assertEqual(dll_directories(venv,base),[own.resolve()])

if __name__=='__main__':unittest.main()
