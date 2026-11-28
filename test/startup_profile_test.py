"""MIT. CPU-only lifecycle instrumentation tests; imports no inference packages."""
import importlib.util,json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

class Lifecycle(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'trace.jsonl'
 def tearDown(self):self.temp.cleanup()
 def load(self,enabled=True):
  with patch.dict(os.environ,{'SOVITSKIT_LIFECYCLE_TRACE':str(self.path)if enabled else ''}):
   spec=importlib.util.spec_from_file_location('lifecycle_test',Path(__file__).resolve().parents[1]/'python/startup_profile.py')
   module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
 def rows(self):return[json.loads(line)for line in self.path.read_text().splitlines()]
 def test_disabled_has_no_wrapping_or_inference_import(self):
  module=self.load(False);original=lambda value:value;obj=SimpleNamespace(call=original)
  module.hook(obj,'call');self.assertIs(obj.call,original)
  with patch.dict('sys.modules',{'onnxruntime':None}):module.install_components(None,None)
  self.assertFalse(self.path.exists())
 def test_result_arguments_metadata_and_request_id_preserved(self):
  module=self.load();value=object();obj=SimpleNamespace(call=lambda x,*,extra:(x,extra))
  module.hook(obj,'call','test',lambda args,kwargs:dict(argumentCount=len(args)))
  module.mark('request.start',requestId=7);self.assertEqual(obj.call(value,extra=2),(value,2))
  rows=self.rows();self.assertEqual(rows[1]['argumentCount'],1);self.assertEqual(rows[1]['requestId'],7)
  self.assertEqual(rows[-1]['spanId'],rows[-2]['spanId']);self.assertEqual(rows[-1]['outcome'],'ok')
 def test_nested_spans_have_parent_ids(self):
  module=self.load();obj=SimpleNamespace(inner=lambda:3);module.hook(obj,'inner')
  obj.outer=lambda:obj.inner();module.hook(obj,'outer');self.assertEqual(obj.outer(),3)
  rows=self.rows();self.assertEqual(rows[1]['parentSpanId'],rows[0]['spanId']);self.assertEqual(rows[2]['spanId'],rows[1]['spanId'])
 def test_cancellation_exception_is_unchanged_and_stack_reusable(self):
  class Cancel(BaseException):pass
  module=self.load();error=Cancel();obj=SimpleNamespace(call=lambda:(_ for _ in ()).throw(error));module.hook(obj,'call')
  with self.assertRaises(Cancel)as caught:obj.call()
  self.assertIs(caught.exception,error);self.assertEqual(self.rows()[-1]['outcome'],'error')
  obj.good=lambda:1;module.hook(obj,'good');obj.good();self.assertIsNone(self.rows()[-1]['parentSpanId'])
 def test_shared_class_alias_is_not_wrapped_twice(self):
  module=self.load()
  class Shared:
   def call(self):return 1
  module.hook(Shared,'call','shared-engine');module.hook(Shared,'call','alias')
  self.assertEqual(Shared().call(),1);self.assertEqual(len(self.rows()),2);self.assertEqual(self.rows()[0]['name'],'shared-engine')
 def test_nvtx_does_not_initialize_cuda(self):
  module=self.load();obj=SimpleNamespace(run=lambda:3)
  def forbidden():raise AssertionError('must not touch uninitialized CUDA')
  cuda=SimpleNamespace(is_initialized=lambda:False,memory_allocated=forbidden,memory_reserved=forbidden)
  with patch.dict(os.environ,{'SOVITSKIT_LIFECYCLE_NVTX':'1'}),patch.dict('sys.modules',{'torch':SimpleNamespace(cuda=cuda)}):
   module.hook(obj,'run','ort.run');self.assertEqual(obj.run(),3)
  self.assertNotIn('torchAllocatedBytes',self.rows()[0])
 def test_nvtx_balanced_on_cancellation_without_synchronizing(self):
  class Cancel(BaseException):pass
  module=self.load();events=[];error=Cancel();obj=SimpleNamespace(run=lambda:(_ for _ in ()).throw(error))
  nvtx=SimpleNamespace(range_push=lambda name:events.append(name),range_pop=lambda:events.append('pop'))
  cuda=SimpleNamespace(is_initialized=lambda:True,memory_allocated=lambda:123,memory_reserved=lambda:456,nvtx=nvtx)
  with patch.dict(os.environ,{'SOVITSKIT_LIFECYCLE_NVTX':'1'}),patch.dict('sys.modules',{'torch':SimpleNamespace(cuda=cuda)}):
   module.hook(obj,'run','ort.run')
   with self.assertRaises(Cancel)as caught:obj.run()
  self.assertIs(caught.exception,error);self.assertEqual(events,['sovitskit.ort.run','pop'])
  self.assertEqual(self.rows()[0]['torchAllocatedBytes'],123);self.assertEqual(self.rows()[0]['torchReservedBytes'],456)
  self.assertEqual(self.rows()[-1]['outcome'],'error')
 def test_bert_stages_preserve_outputs_and_describe_inputs_without_gpu(self):
  module=self.load();result=object();input_ids=SimpleNamespace(shape=(1,5),dtype='int64',device='cpu')
  base=SimpleNamespace(forward=lambda **kwargs:result);head=SimpleNamespace(forward=lambda value:value)
  model=SimpleNamespace(bert=base,cls=head)
  model.forward=lambda **kwargs:head.forward(base.forward(**kwargs))
  pre=SimpleNamespace(tokenizer=lambda text,**kwargs:dict(input_ids=input_ids))
  pre.get_bert_feature=lambda text,word2ph:model.forward(**pre.tokenizer(text,return_tensors='pt'))
  voice=SimpleNamespace(text_preprocessor=pre,bert_model=model,cnhuhbert_model=SimpleNamespace(model=SimpleNamespace()),vits_model=SimpleNamespace())
  upstream=SimpleNamespace(torchaudio=SimpleNamespace())
  class Ort:
   def run(self):return 1
  with patch.dict('sys.modules',{'onnxruntime':SimpleNamespace(InferenceSession=Ort)}):
   module.install_components(voice,upstream)
   self.assertIs(pre.get_bert_feature('abc',[1,2,1]),result)
  rows=self.rows();start={x['name']:x for x in rows if x['event']=='start'}
  self.assertEqual(start['text.get_bert_feature']['characters'],3)
  self.assertNotIn('text',start['text.get_bert_feature']);self.assertNotIn('word2ph',start['text.get_bert_feature'])
  with patch.dict(os.environ,{'SOVITSKIT_TRACE_TEXT':'1'}):
   pre.get_bert_feature('abc',[1,2,1])
  replay=[x for x in self.rows() if x['name']=='text.get_bert_feature' and x['event']=='start'][-1]
  self.assertEqual((replay['text'],replay['word2ph']),('abc',[1,2,1]))
  self.assertEqual(start['bert.model']['inputs']['input_ids'],dict(shape=[1,5],dtype='int64',device='cpu'))
  for name in ['bert.tokenize','bert.model','bert.encoder','bert.mlm_head']:
   self.assertIn(name,start);self.assertEqual(next(x for x in rows if x['name']==name and x['event']=='end')['outcome'],'ok')
 def test_explicit_diagnostic_clock_aligns_events_and_disabled_trace_does_not_call_it(self):
  module=self.load();module._cupti_clock=lambda:123456;module.mark('diagnostic')
  self.assertEqual(self.rows()[0]['cuptiNs'],123456)
  disabled=self.load(False)
  def forbidden():raise AssertionError('disabled trace must not call CUPTI')
  disabled._cupti_clock=forbidden;disabled.mark('disabled')

if __name__=='__main__':unittest.main()
