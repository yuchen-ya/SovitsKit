"""MIT. Real CPU tensor serialization/identity/RNG checks; no speech model/GPU."""
import tempfile,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
import numpy as np
from reference_cache import ReferenceFeatures,equal
from worker import guard_reference,ReferenceResourceFailure

class Voice:
 def __init__(self,random=False):self.calls=0;self.random=random;self.prompt_cache={}
 def set_ref_audio(self,path):
  self.calls+=1
  if self.random=='numpy':np.random.rand()
  elif self.random:torch.rand(1)
  self.prompt_cache.update(prompt_semantic=torch.arange(5),refer_spec=[(torch.ones(2,3,dtype=torch.float16),torch.zeros(1,8))],raw_audio=torch.arange(8).float().reshape(1,8),raw_sr=32000,ref_audio_path=path)

class Cache(unittest.TestCase):
 def setUp(self):self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'entry'
 def tearDown(self):self.temp.cleanup()
 def wrap(self,voice,version=1):return ReferenceFeatures(voice,self.path,'cpu',lambda audio:dict(audio='same-audio-hash',version=version))
 def test_lossless_build_and_new_instance_hit(self):
  first=Voice();a=self.wrap(first);first.set_ref_audio('voice.wav');self.assertEqual(a.stats['status'],'built')
  second=Voice();b=self.wrap(second);second.set_ref_audio('moved.wav');self.assertEqual(b.stats['status'],'hit');self.assertEqual(second.calls,0)
  self.assertTrue(equal(first.prompt_cache['refer_spec'],second.prompt_cache['refer_spec']));self.assertTrue(torch.equal(first.prompt_cache['prompt_semantic'],second.prompt_cache['prompt_semantic']))
  self.assertEqual(second.prompt_cache['ref_audio_path'],'moved.wav');b.begin_request();self.assertEqual(b.stats['status'],'session-reuse')
 def test_identity_mismatch_recomputes_without_overwriting(self):
  first=Voice();self.wrap(first);first.set_ref_audio('voice.wav');before=(self.path/'manifest.json').read_bytes()
  second=Voice();cache=self.wrap(second,2);second.set_ref_audio('voice.wav');self.assertEqual(cache.stats['status'],'rejected');self.assertEqual(second.calls,1);self.assertEqual(before,(self.path/'manifest.json').read_bytes())
 def test_corrupt_payload_rejected_without_overwriting(self):
  first=Voice();self.wrap(first);first.set_ref_audio('voice.wav');(self.path/'features.pt').write_bytes(b'corrupt')
  second=Voice();cache=self.wrap(second);second.set_ref_audio('voice.wav');self.assertEqual(cache.stats['status'],'rejected');self.assertEqual((self.path/'features.pt').read_bytes(),b'corrupt')
 def test_foreign_directory_is_preserved(self):
  self.path.mkdir();(self.path/'user.txt').write_text('keep');voice=Voice();cache=self.wrap(voice);voice.set_ref_audio('voice.wav')
  self.assertEqual(cache.stats['status'],'rejected');self.assertEqual(list(self.path.iterdir()),[self.path/'user.txt'])
 def test_non_cpu_rng_consuming_reference_is_not_cached(self):
  voice=Voice(random='numpy');cache=self.wrap(voice);voice.set_ref_audio('voice.wav');self.assertEqual(cache.stats['status'],'bypass');self.assertFalse(self.path.exists())
 def test_cpu_rng_post_state_is_replayed_exactly(self):
  torch.manual_seed(9001);voice=Voice(random=True);cache=self.wrap(voice);voice.set_ref_audio('voice.wav');expected=torch.rand(4)
  torch.manual_seed(9001);second=Voice(random=True);loaded=self.wrap(second);second.set_ref_audio('voice.wav')
  self.assertEqual(loaded.stats['status'],'hit');self.assertEqual(second.calls,0);self.assertTrue(torch.equal(torch.rand(4),expected))
 def test_different_starting_cpu_rng_recomputes(self):
  torch.manual_seed(9001);first=Voice();self.wrap(first);first.set_ref_audio('voice.wav')
  torch.manual_seed(42);second=Voice();cache=self.wrap(second);second.set_ref_audio('voice.wav')
  self.assertEqual(cache.stats['status'],'rejected');self.assertEqual(second.calls,1)
 def test_training_state_is_not_cached(self):
  voice=Voice();voice.vits_model=type('Training',(),{'modules':lambda self:[self],'training':True})()
  cache=self.wrap(voice);voice.set_ref_audio('voice.wav');self.assertEqual(cache.stats['status'],'bypass');self.assertFalse(self.path.exists())
 def test_resource_failure_bypasses_upstream_exception_reload(self):
  class OOM(RuntimeError):pass
  guarded=guard_reference(lambda:(_ for _ in()).throw(OOM('CUDA out of memory')),lambda:{},OOM)
  with self.assertRaises(ReferenceResourceFailure):
   try:guarded()
   except Exception:self.fail('Fatal reference error reached a generic model-reload handler')
 def test_masked_cache_cuda_failure_is_fatal_but_normal_return_is_preserved(self):
  guarded=guard_reference(lambda value:value,lambda:{'reason':'CUDA error: invalid operation'},RuntimeError)
  with self.assertRaises(ReferenceResourceFailure):guarded(7)
  self.assertEqual(guard_reference(lambda value:value,lambda:{'reason':None},RuntimeError)(7),7)

if __name__=='__main__':
 result=unittest.main(exit=False)
 assert not torch.cuda.is_initialized();sys.exit(not result.result.wasSuccessful())
