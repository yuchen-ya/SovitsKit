"""MIT. Isolated real G2PW input capture/replay; no TTS models or new dependencies."""
import time
started=time.perf_counter()
import argparse,json,os,sys,hashlib,subprocess
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=Path,required=True);parser.add_argument('--request',type=Path)
parser.add_argument('--out',type=Path,required=True);parser.add_argument('--provider',choices=['cpu','cuda'],required=True)
parser.add_argument('--replay',type=Path);parser.add_argument('--expected',type=Path)
parser.add_argument('--arena',choices=['default','same'],default='default');parser.add_argument('--profile',action='store_true')
parser.add_argument('--torch-context',action='store_true');parser.add_argument('--runs',type=int,default=3)
args=parser.parse_args()
for name in ['config','request','replay','expected']:
 value=getattr(args,name)
 if value is not None:setattr(args,name,value.resolve())
out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
config=json.loads(args.config.read_text(encoding='utf-8-sig'));base=args.config.resolve().parent
source=(base/config['source']).resolve();bert=(base/config['models']['bert']).resolve()
model=source/'GPT_SoVITS/text/G2PWModel/g2pW.onnx'
if not model.is_file():raise FileNotFoundError('Required local G2PW model missing; no downloads')
if args.provider=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',bert_path=str(bert),version='v2ProPlus')
os.chdir(source);sys.path[:0]=[str(source),str(source/'GPT_SoVITS')]
report=dict(pid=os.getpid(),parentPid=os.getppid(),mode='replay'if args.replay else'capture',profileEnabled=args.profile,providerRequested=args.provider,sessions=[],runs=[],frontend=[],inputPreparation=[],runBoundary='blocking session.run returning CPU NumPy arrays, including output copy/synchronization')
report['externalProfiler']=os.environ.get('SOVITSKIT_EXTERNAL_PROFILE')
report['environment']={key:os.environ.get(key)for key in ['CUDA_MODULE_LOADING','CUDA_CACHE_PATH','CUDA_CACHE_DISABLE','CUDA_CACHE_MAXSIZE','NVIDIA_TF32_OVERRIDE','OMP_NUM_THREADS','MKL_NUM_THREADS','TOKENIZERS_PARALLELISM']}
def device_sample():
 try:return subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
 except Exception as error:return type(error).__name__
report['deviceBefore']=device_sample()
with(out/'owned.json').open('x')as file:json.dump(dict(pid=os.getpid(),parentPid=os.getppid(),executable=sys.executable),file)
def save():
 (out/'progress.json').write_text(json.dumps(report,indent=2),encoding='utf8')
def stamp(label,begin):
 report[label]=(time.perf_counter()-begin)*1000;save()
begin=time.perf_counter();import numpy as np;import torch;import onnxruntime as ort;stamp('importsMs',begin)
report.update(ortVersion=ort.__version__,ortBuild=ort.get_build_info(),availableProviders=ort.get_available_providers(),torchVersion=torch.__version__)
report['torchNumThreads']=torch.get_num_threads()
if args.torch_context:
 begin=time.perf_counter();torch.cuda.init();torch.cuda.synchronize();stamp('torchContextInitMs',begin)
original_init=ort.InferenceSession.__init__;original_run=ort.InferenceSession.run
options={'arena_extend_strategy':'kSameAsRequested'}if args.arena=='same'else{}
providers=[('CUDAExecutionProvider',options),'CPUExecutionProvider']if args.provider=='cuda'else['CPUExecutionProvider']
def initialize(self,*pos,**kw):
 so=kw.get('sess_options')
 if so is None:so=ort.SessionOptions();so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL;so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL;so.intra_op_num_threads=2
 if args.profile:so.enable_profiling=True;so.profile_file_prefix=str(out/'ort-profile')
 kw.update(sess_options=so,providers=providers)
 if report['externalProfiler']:torch.cuda.nvtx.range_push('g2pw.session.create')
 begin=time.perf_counter()
 try:original_init(self,*pos,**kw)
 finally:
  if report['externalProfiler']:torch.cuda.nvtx.range_pop()
 record=dict(createMs=(time.perf_counter()-begin)*1000,providers=self.get_providers(),providerOptions=self.get_provider_options(),intraOpThreads=so.intra_op_num_threads,interOpThreads=so.inter_op_num_threads,executionMode=str(so.execution_mode),graphOptimization=str(so.graph_optimization_level),enableMemPattern=so.enable_mem_pattern,enableCpuMemArena=so.enable_cpu_mem_arena)
 report['sessions'].append(record);save()
 if args.provider=='cuda'and'CUDAExecutionProvider'not in record['providers']:raise RuntimeError('CUDA EP requested but not actually loaded; refusing silent fallback')
def run(self,names,inputs,*pos,**kw):
 index=len(report['runs']);record=dict(index=index,inputs={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.tobytes()).hexdigest())for k,v in inputs.items()},providers=self.get_providers())
 report['runs'].append(record);np.savez(out/f'input-{index}.npz',**inputs);save()
 if report['externalProfiler']:torch.cuda.nvtx.range_push(f'g2pw.run.{index}')
 begin=time.perf_counter()
 try:result=original_run(self,names,inputs,*pos,**kw)
 finally:
  record['runWallMs']=(time.perf_counter()-begin)*1000
  if report['externalProfiler']:torch.cuda.nvtx.range_pop()
 record['outputs']=[dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.tobytes()).hexdigest(),finite=bool(np.isfinite(v).all()))for v in result]
 record['providersAfter']=self.get_providers()
 np.savez(out/f'output-{index}.npz',**{f'output_{i}':v for i,v in enumerate(result)})
 if args.expected:
  with np.load(args.expected)as expected:
   comparisons=[]
   for i,value in enumerate(result):
    target=expected[f'output_{i}'];diff=value.astype(np.float64)-target.astype(np.float64)
    comparisons.append(dict(bitwise=bool(np.array_equal(value,target)),argmaxEqual=bool(np.array_equal(value.argmax(axis=1),target.argmax(axis=1))),maxAbs=float(np.abs(diff).max()),relativeRmse=float(np.sqrt(np.mean(diff**2))/max(np.sqrt(np.mean(target.astype(np.float64)**2)),1e-12))))
  record['comparisons']=comparisons
 save();return result
ort.InferenceSession.__init__=initialize;ort.InferenceSession.run=run
session=None
try:
 if args.replay:
  begin=time.perf_counter();ort.preload_dlls();stamp('ortPreloadMs',begin)
  session=ort.InferenceSession(str(model))
  with np.load(args.replay)as packed:inputs={key:packed[key].copy()for key in packed.files}
  for _ in range(args.runs):session.run([],inputs)
 else:
  if not args.request:raise ValueError('capture requires --request')
  request=json.loads(args.request.read_text(encoding='utf-8-sig'))['request']
  begin=time.perf_counter();from text.g2pw import onnx_api;stamp('g2pwSupportImportMs',begin)
  original_prepare=onnx_api.prepare_onnx_input
  def prepare_input(*pos,**kw):
   begin=time.perf_counter();value=original_prepare(*pos,**kw)
   report['inputPreparation'].append(dict(wallMs=(time.perf_counter()-begin)*1000));save();return value
  onnx_api.prepare_onnx_input=prepare_input
  begin=time.perf_counter();from text.cleaner import clean_text;stamp('cleanerImportMs',begin)
  for text in [config['reference']['text'],request['text']]:
   begin=time.perf_counter();phones,word2ph,normalized=clean_text(text,'zh','v2ProPlus');wall=(time.perf_counter()-begin)*1000
   report['frontend'].append(dict(text=text,normalized=normalized,phones=phones,word2ph=word2ph,wallMs=wall));save()
  if args.profile:
   from text.chinese2 import g2pw
   session=g2pw._g2pw.session_g2pw
 if args.profile and session is not None:report['profileFile']=session.end_profiling()
 report['complete']=True
finally:
 report['deviceResident']=device_sample()
 begin=time.perf_counter();digest=hashlib.sha256()
 with model.open('rb')as file:
  for block in iter(lambda:file.read(1024*1024),b''):digest.update(block)
 report.update(modelSha256=digest.hexdigest(),modelBytes=model.stat().st_size,postRunModelHashMs=(time.perf_counter()-begin)*1000)
 report['processScriptMs']=(time.perf_counter()-started)*1000;save()
 with(out/'report.json').open('x',encoding='utf8')as file:json.dump(report,file,indent=2,ensure_ascii=False)
print(json.dumps(dict(complete=report.get('complete',False),createMs=[s['createMs']for s in report['sessions']],runMs=[r.get('runWallMs')for r in report['runs']],profile=args.profile)))
