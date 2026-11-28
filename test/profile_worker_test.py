"""MIT. CPU/mock diagnostic-output tests; no Python worker, GPU or real CUPTI activity."""
import importlib.util,json,os,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
WRAPPER=Path(__file__).resolve().parents[1]/'scripts/profile-worker.py'

class Capture(unittest.TestCase):
 def exercise(self,fail=False,with_state=False):
  previous=Path.cwd()
  with tempfile.TemporaryDirectory()as directory:
   root=Path(directory);(root/'other').mkdir();(root/'protocol').write_text('{}\n',encoding='utf8')
   state=SimpleNamespace(started=False,finished=False);clock=SimpleNamespace(_cupti_clock=None,install_components=lambda *args:None)
   class Activity:
    def __init__(self,path):pass
    def start(self):state.started=True
    def timestamp(self):return 123
    def finish(self):state.finished=True;return dict(records=['saved'],errors=[])
   def run_worker(*args,**kwargs):
    os.chdir(root/'other')
    if fail:raise RuntimeError('worker failed')
    if with_state:
     model=SimpleNamespace(forward=lambda **kwargs:kwargs['value']);clock.install_components(SimpleNamespace(bert_model=model),None)
     self.assertEqual(model.forward(value=1),1);self.assertEqual(model.forward(value=2),2)
   try:
    os.chdir(root)
    argv=[str(WRAPPER),'protocol','--jit-library','unused.dll','--jit-out','capture.json']+(['--runtime-state','state.json']if with_state else[])
    with patch.object(sys,'argv',argv),patch.object(sys,'path',list(sys.path)),patch.dict(sys.modules,{'cupti_jit':SimpleNamespace(Activity=Activity),'startup_profile':clock,'runtime_state':SimpleNamespace(snapshot=lambda torch,model,inputs:dict(value=inputs['value'])),'torch':SimpleNamespace()}),patch('runpy.run_path',run_worker),patch('atexit.register'):
     spec=importlib.util.spec_from_file_location('profile_wrapper_test',WRAPPER);module=importlib.util.module_from_spec(spec)
     if fail:
      with self.assertRaisesRegex(RuntimeError,'worker failed'):spec.loader.exec_module(module)
     else:spec.loader.exec_module(module)
    self.assertEqual(json.loads((root/'capture.json').read_text()),dict(records=['saved'],errors=[]))
    self.assertFalse((root/'other/capture.json').exists());self.assertTrue(state.finished);self.assertIsNone(clock._cupti_clock)
    if with_state:self.assertEqual(json.loads((root/'state.json').read_text()),dict(value=1));self.assertFalse((root/'other/state.json').exists())
   finally:os.chdir(previous)
 def test_relative_output_survives_worker_chdir(self):self.exercise()
 def test_worker_error_still_flushes_to_reserved_output(self):self.exercise(True)
 def test_runtime_state_is_captured_once_to_reserved_absolute_output(self):self.exercise(with_state=True)

if __name__=='__main__':unittest.main()
