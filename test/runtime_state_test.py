"""MIT. CPU metadata checks, not model inference or real GPU context testing."""
import importlib.util,json,sys,unittest,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
spec=importlib.util.spec_from_file_location('runtime_state',Path(__file__).resolve().parents[1]/'scripts/runtime_state.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class State(unittest.TestCase):
 def test_cpu_snapshot_never_initializes_or_queries_cuda_context(self):
  def forbidden(*args,**kwargs):raise AssertionError('must not initialize or query CUDA for metadata')
  with patch('psutil.Process',return_value=SimpleNamespace(memory_maps=lambda:[])),patch.object(torch.cuda,'is_initialized',return_value=False),patch.object(torch.cuda,'init',forbidden),patch.object(torch.cuda,'current_stream',forbidden):
   value=module.snapshot(torch,inputs={'input_ids':torch.ones(1,15,dtype=torch.int64)})
  self.assertFalse(value['cudaInitialized']);self.assertNotIn('driver',value);self.assertEqual(value['inputs']['input_ids'],dict(shape=[1,15],dtype='torch.int64',device='cpu'))
 def test_environment_is_a_fixed_parameter_allowlist(self):
  with patch.dict('os.environ',{'NVIDIA_API_KEY':'must-not-appear','CUDA_MODULE_DATA_LOADING':'EAGER'}),patch('psutil.Process',return_value=SimpleNamespace(memory_maps=lambda:[])),patch.object(torch.cuda,'is_initialized',return_value=False):value=module.snapshot(torch)
  self.assertEqual(value['environment']['CUDA_MODULE_DATA_LOADING'],'EAGER');self.assertNotIn('must-not-appear',json.dumps(value))
 @unittest.skipUnless(os.name=='nt','Windows driver metadata test')
 def test_no_current_context_does_not_query_a_torch_stream_or_create_one(self):
  def forbidden(*args,**kwargs):raise AssertionError('must not create or query a missing context')
  driver=SimpleNamespace(cuDriverGetVersion=lambda value:0,cuModuleGetLoadingMode=lambda value:0,cuCtxGetFlags=lambda value:201,cuCtxGetDevice=lambda value:201,cuCtxGetCurrent=lambda value:0,cuCtxGetApiVersion=forbidden)
  with patch('psutil.Process',return_value=SimpleNamespace(memory_maps=lambda:[])),patch.object(torch.cuda,'is_initialized',return_value=True),patch.object(torch.cuda,'current_stream',forbidden),patch.object(module.C,'WinDLL',return_value=driver):value=module.snapshot(torch)
  self.assertIsNone(value['driver']['context']['handle']);self.assertNotIn('streamHandle',value);self.assertNotIn('contextApiVersion',value['driver'])

if __name__=='__main__':unittest.main()
