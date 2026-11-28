"""MIT. Process-local JIT activity adapter for the separately installed NVIDIA CUPTI 13 SDK.
ABI declarations follow cupti_activity.h (CUpti_ActivityJit2); no SDK binary is bundled.
"""
import ctypes as C
import os
from pathlib import Path

def interval_ms(intervals):
 total=0;edge=None
 for start,end in sorted(intervals):
  if end<=start:continue
  if edge is None or start>edge:total+=end-start
  elif end>edge:total+=end-edge
  edge=max(edge or end,end)
 return total/1e6

def summarize(records,start=None,end=None):
 """Clip and union timestamps; concurrent JIT work must not be double-counted as wall time."""
 groups={};all_intervals=[];invalid=0
 for operation,label in [(1,'load'),(2,'store'),(3,'compile')]:
  intervals=[];keys=set()
  for row in records:
   if row['operation']!=operation:continue
   a,b=row['startNs'],row['endNs']
   if a<=0 or b<a:invalid+=1;continue
   a=max(a,start)if start is not None else a;b=min(b,end)if end is not None else b
   if b<=a:continue
   intervals.append((a,b));keys.add(row.get('cachePath'))
  groups[label]=dict(count=len(intervals),sumMs=sum(b-a for a,b in intervals)/1e6,unionMs=interval_ms(intervals),cachePaths=sorted(x for x in keys if x))
  all_intervals+=intervals
 captured=interval_ms(all_intervals)
 return dict(operations=groups,jitUnionMs=captured,nonJitWallMs=max(0,(end-start)/1e6-captured)if start is not None and end is not None else None,invalidTimingRecords=invalid)

class Jit(C.Structure):
 _fields_=[('kind',C.c_uint32),('entryType',C.c_uint32),('operation',C.c_uint32),('device',C.c_uint32),('start',C.c_uint64),('end',C.c_uint64),('correlationId',C.c_uint32),('padding',C.c_uint32),('unitId',C.c_uint64),('cacheSize',C.c_uint64),('cachePath',C.c_char_p),('processId',C.c_uint32),('threadId',C.c_uint32)]

class Activity:
 def __init__(self,path):
  if os.name!='nt'or C.sizeof(C.c_void_p)!=8:raise RuntimeError('CUPTI 13 diagnostic requires Windows x64')
  self.path=Path(path).resolve();self.handle=os.add_dll_directory(str(self.path.parent));self.lib=C.WinDLL(str(self.path))
  self.records=[];self.buffers={};self.errors=[];self.dropped=0;self.started=False;self.ever_started=False
  self.lib.cuptiGetVersion.argtypes=[C.POINTER(C.c_uint32)]
  self.lib.cuptiGetTimestamp.argtypes=[C.POINTER(C.c_uint64)]
  value=C.c_uint32();self.check(self.lib.cuptiGetVersion(C.byref(value)));self.version=value.value
  if self.version!=130001:raise RuntimeError('JIT2 decoder was checked only against the installed CUPTI 130001 ABI')
  self.lib.cuptiActivityGetNextRecord.argtypes=[C.c_void_p,C.c_size_t,C.POINTER(C.c_void_p)]
  self.lib.cuptiActivityGetNumDroppedRecords.argtypes=[C.c_void_p,C.c_uint32,C.POINTER(C.c_size_t)]
  self.lib.cuptiActivityFlushAll.argtypes=[C.c_uint32]
  self.lib.cuptiActivityEnable.argtypes=[C.c_uint32];self.lib.cuptiActivityDisable.argtypes=[C.c_uint32]
  self.requestType=C.WINFUNCTYPE(None,C.POINTER(C.c_void_p),C.POINTER(C.c_size_t),C.POINTER(C.c_size_t))
  self.completeType=C.WINFUNCTYPE(None,C.c_void_p,C.c_uint32,C.c_void_p,C.c_size_t,C.c_size_t)
  self.requestCallback=self.requestType(self.request);self.completeCallback=self.completeType(self.complete)
  self.lib.cuptiActivityRegisterCallbacks.argtypes=[self.requestType,self.completeType]
 def check(self,code):
  if code:raise RuntimeError(f'CUPTI failed with result {code}; no JIT diagnosis is available')
 def timestamp(self):
  value=C.c_uint64();self.check(self.lib.cuptiGetTimestamp(C.byref(value)));return value.value
 def request(self,buffer,size,max_records):
  try:
   storage=C.create_string_buffer(4*1024*1024+8);address=(C.addressof(storage)+7)&~7
   self.buffers[address]=storage;buffer[0]=address;size[0]=4*1024*1024;max_records[0]=0
  except Exception as error:self.errors.append(str(error));buffer[0]=None;size[0]=0
 def complete(self,context,stream,buffer,size,valid):
  try:
   record=C.c_void_p()
   while valid:
    code=self.lib.cuptiActivityGetNextRecord(buffer,valid,C.byref(record))
    if code:
     # CUPTI_ERROR_MAX_LIMIT_REACHED is the normal end of a buffer.
     if code!=12:self.errors.append(f'GetNextRecord result {code}')
     break
    if C.cast(record,C.POINTER(C.c_uint32)).contents.value!=52:continue
    value=C.cast(record,C.POINTER(Jit)).contents
    if len(self.records)>=100000:self.errors.append('JIT record limit reached');break
    self.records.append(dict(entryType=value.entryType,operation=value.operation,device=value.device,startNs=value.start,endNs=value.end,durationMs=(value.end-value.start)/1e6,correlationId=value.correlationId,unitId=value.unitId,cacheSize=value.cacheSize,cachePath=value.cachePath.decode('utf8',errors='replace')if value.cachePath else None,processId=value.processId,threadId=value.threadId))
   dropped=C.c_size_t();self.check(self.lib.cuptiActivityGetNumDroppedRecords(context,stream,C.byref(dropped)));self.dropped+=dropped.value
  except Exception as error:self.errors.append(str(error))
  finally:self.buffers.pop(buffer,None)
 def start(self):
  self.check(self.lib.cuptiActivityRegisterCallbacks(self.requestCallback,self.completeCallback))
  self.check(self.lib.cuptiActivityEnable(52));self.started=True;self.ever_started=True
 def finish(self):
  if self.started:
   try:
    self.check(self.lib.cuptiActivityFlushAll(0));self.check(self.lib.cuptiActivityDisable(52));self.check(self.lib.cuptiFinalize())
   finally:self.started=False
  return dict(cuptiVersion=self.version,recordAbi='CUDA 13 CUpti_ActivityJit2',library=str(self.path),records=self.records,dropped=self.dropped,errors=self.errors,activityWasEnabled=self.ever_started,coverageComplete=self.ever_started and not self.dropped and not self.errors)
