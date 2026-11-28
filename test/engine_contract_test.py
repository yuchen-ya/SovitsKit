"""CPU-only contract tests. No TensorRT import, engine build or inference."""
import json,tempfile,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from trt_contract import engine_contract,validate_identity,guarded_initialization,CacheCompatibilityError

class Contracts(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'manifest.json'
  self.expected=dict(tensorrt='recorded',gpuUuid='gpu',weights='weights',engineContract=engine_contract('gpt','def prepare():pass'))
 def tearDown(self):self.temp.cleanup()
 def test_reject_each_identity_change(self):
  manifest=dict(validated=True,identity=self.expected);validate_identity(self.path,manifest,self.expected)
  for field in ['tensorrt','gpuUuid','weights']:
   changed={**self.expected,field:'changed'}
   with self.assertRaises(CacheCompatibilityError):validate_identity(self.path,manifest,changed)
  for field in ['os','architecture','exporterSha256','build']:
   changed={**self.expected, 'engineContract':{**self.expected['engineContract'],field:'changed'}}
   with self.assertRaises(CacheCompatibilityError):validate_identity(self.path,manifest,changed)
 def test_legacy_not_automatically_accepted(self):
  old={k:v for k,v in self.expected.items()if k!='engineContract'}
  with self.assertRaises(CacheCompatibilityError):validate_identity(self.path,dict(validated=True,identity=old),self.expected)
 def test_stale_sidecar_rejected(self):
  old={k:v for k,v in self.expected.items()if k!='engineContract'}
  self.path.write_text(json.dumps(dict(validated=True,identity=old)))
  Path(str(self.path)+'.contract-v2.json').write_text(json.dumps(dict(localBuildAttested=True,legacyManifestSha256='wrong',engineContract=self.expected['engineContract'])))
  with self.assertRaises(CacheCompatibilityError):validate_identity(self.path,json.loads(self.path.read_text()),self.expected)
 def test_partial_allocation_error_is_fatal_not_runtime_fallback(self):
  @guarded_initialization
  class Broken:
   def __init__(self):self.partial=object();raise RuntimeError('CUDA out of memory')
  obj=Broken.__new__(Broken)
  with self.assertRaises(MemoryError):obj.__init__()
  self.assertEqual(obj.__dict__,{})

if __name__=='__main__':unittest.main()
