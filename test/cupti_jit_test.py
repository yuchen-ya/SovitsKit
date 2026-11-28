"""MIT. CPU-only adapter ABI/mock-buffer tests; not a real GPU JIT trace."""
import ctypes as C,importlib.util,unittest
from pathlib import Path
from types import SimpleNamespace
spec=importlib.util.spec_from_file_location('cupti_jit',Path(__file__).resolve().parents[1]/'scripts/cupti_jit.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class Adapter(unittest.TestCase):
 def adapter(self):
  value=object.__new__(module.Activity);value.records=[];value.errors=[];value.buffers={};value.dropped=0;return value
 def test_aligned_buffer_and_72_byte_record_decode(self):
  self.assertEqual(C.sizeof(module.Jit),72);value=self.adapter()
  buffer=C.c_void_p();size=C.c_size_t();maximum=C.c_size_t(10)
  value.request(C.pointer(buffer),C.pointer(size),C.pointer(maximum))
  self.assertEqual(buffer.value%8,0);self.assertGreater(size.value,0);self.assertEqual(maximum.value,0)
  record=module.Jit(kind=52,entryType=1,operation=3,device=0,start=1000000,end=3500000,correlationId=9,unitId=42,cacheSize=123,cachePath=b'private/hash',processId=7,threadId=8)
  count=0
  def next_record(_buffer,_size,output):
   nonlocal count
   count+=1
   if count>1:return 12
   output._obj.value=C.addressof(record);return 0
  def dropped(_context,_stream,output):output._obj.value=0;return 0
  value.lib=SimpleNamespace(cuptiActivityGetNextRecord=next_record,cuptiActivityGetNumDroppedRecords=dropped)
  value.complete(None,0,buffer.value,size.value,C.sizeof(record))
  self.assertFalse(value.errors);self.assertFalse(value.buffers);self.assertEqual(len(value.records),1)
  self.assertEqual(value.records[0]['durationMs'],2.5);self.assertEqual(value.records[0]['cachePath'],'private/hash');self.assertEqual(value.records[0]['unitId'],42)
 def test_unexpected_result_is_reported_and_buffer_is_released(self):
  value=self.adapter();value.buffers[8]=object()
  def dropped(_context,_stream,output):output._obj.value=3;return 0
  value.lib=SimpleNamespace(cuptiActivityGetNextRecord=lambda *args:7,cuptiActivityGetNumDroppedRecords=dropped)
  value.complete(None,0,8,100,100)
  self.assertEqual(value.errors,['GetNextRecord result 7']);self.assertEqual(value.dropped,3);self.assertFalse(value.buffers)
 def test_overlapping_work_is_clipped_and_not_double_counted(self):
  rows=[dict(operation=3,startNs=1000000,endNs=5000000,cachePath='a'),dict(operation=3,startNs=2000000,endNs=6000000,cachePath='b'),dict(operation=1,startNs=5000000,endNs=8000000,cachePath='c')]
  summary=module.summarize(rows,3000000,10000000)
  self.assertEqual(summary['operations']['compile']['sumMs'],5);self.assertEqual(summary['operations']['compile']['unionMs'],3)
  self.assertEqual(summary['jitUnionMs'],5);self.assertEqual(summary['nonJitWallMs'],2)
 def test_invalid_timestamp_cannot_become_a_measured_compile_duration(self):
  summary=module.summarize([dict(operation=3,startNs=0,endNs=0)],1,2000001)
  self.assertEqual(summary['invalidTimingRecords'],1);self.assertEqual(summary['jitUnionMs'],0);self.assertEqual(summary['nonJitWallMs'],2)
 def test_never_enabled_capture_cannot_claim_complete_coverage(self):
  value=self.adapter();value.version=130001;value.path=Path('installed-sdk.dll');value.started=False;value.ever_started=False
  self.assertFalse(value.finish()['coverageComplete']);self.assertFalse(value.finish()['activityWasEnabled'])

if __name__=='__main__':unittest.main()
