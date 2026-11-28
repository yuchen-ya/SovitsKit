"""MIT. Real BERT diagnosis; feature expansion follows GPT-SoVITS MIT TextPreprocessor.
Optional backend probes are not production defaults. See THIRD_PARTY_NOTICES.md.
"""
import argparse,json,os,time,hashlib
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=Path,required=True);parser.add_argument('--trace',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True);parser.add_argument('--runs',type=int,default=3)
parser.add_argument('--disable-lt',action='store_true');parser.add_argument('--encoder-only',action='store_true')
parser.add_argument('--sync',action='store_true');parser.add_argument('--expected',type=Path)
parser.add_argument('--cpu-mask',action='store_true')
parser.add_argument('--side-stream',action='store_true',help='Diagnostic: match worker non-default CUDA inference stream')
parser.add_argument('--runtime-state',action='store_true',help='Diagnostic metadata before the first model call; not a baseline timing')
parser.add_argument('--match-request-policy',action='store_true',help='Diagnostic: apply the worker request cuDNN TF32=False policy before model load')
parser.add_argument('--jit-library',type=Path,help='Optional installed CUPTI 13 DLL; separate process-local JIT diagnostic, never an unprofiled timing')
args=parser.parse_args();started=time.perf_counter();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
config=json.loads(args.config.read_text(encoding='utf-8-sig'));model_path=(args.config.resolve().parent/config['models']['bert']).resolve()
texts=[x for x in map(json.loads,args.trace.read_text(encoding='utf8').splitlines())if x['name']=='text.get_bert_feature'and x['event']=='start']
if not texts or any('text' not in item or 'word2ph' not in item for item in texts):
 raise ValueError('Replay requires a private trace captured with SOVITSKIT_TRACE_TEXT=1')
if args.disable_lt:os.environ['DISABLE_ADDMM_CUDA_LT']='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
report=dict(pid=os.getpid(),parentPid=os.getppid(),encoderOnly=args.encoder_only,cpuMask=args.cpu_mask,explicitSynchronization=args.sync,externalProfiler=os.environ.get('SOVITSKIT_EXTERNAL_PROFILE'),environment={k:os.environ.get(k)for k in ['CUDA_CACHE_PATH','CUDA_CACHE_MAXSIZE','CUDA_DISABLE_PTX_JIT','CUDA_FORCE_PTX_JIT','DISABLE_ADDMM_CUDA_LT']},runs=[],stages=[])
report['probeOptions']={key:getattr(args,key)for key in ['encoder_only','disable_lt','cpu_mask','side_stream','sync','match_request_policy','runtime_state']}
with(out/'owned.json').open('x')as file:json.dump(dict(pid=os.getpid(),executable=__import__('sys').executable),file)
jit=None
if args.jit_library:
 if report['externalProfiler']:raise ValueError('Run CUPTI directly in its own diagnostic process, without Nsight')
 from cupti_jit import Activity
 import atexit
 jit=Activity(args.jit_library);jit.start();atexit.register(jit.finish)
 report['directCuptiJit']=True
def save():
 (out/'progress.json').write_text(json.dumps(report,indent=2,ensure_ascii=True),encoding='utf8')
def stage(name,fn):
 nvtx=report['externalProfiler']and 'torch'in globals()and torch.cuda.is_initialized()
 if nvtx:torch.cuda.nvtx.range_push('bert-probe.'+name)
 begin=time.perf_counter();jit_begin=jit.timestamp()if jit else None
 try:return fn()
 finally:
  report['stages'].append(dict(name=name,ms=(time.perf_counter()-begin)*1000,cuptiStartNs=jit_begin,cuptiEndNs=jit.timestamp()if jit else None))
  if nvtx:torch.cuda.nvtx.range_pop()
begin=time.perf_counter();import numpy as np;import torch;import importlib.metadata as metadata;import sys
from transformers import AutoTokenizer,AutoModelForMaskedLM
report.update(importMs=(time.perf_counter()-begin)*1000,torchVersion=torch.__version__,transformersVersion=metadata.version('transformers'),numpyVersion=np.__version__,python=sys.version,executable=sys.executable,scriptSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
torch.set_num_threads(config['threads']);torch.manual_seed(9001)
if args.match_request_policy:torch.backends.cudnn.allow_tf32=False
tokenizer=stage('load.tokenizer',lambda:AutoTokenizer.from_pretrained(model_path,local_files_only=True))
model=stage('load.model',lambda:AutoModelForMaskedLM.from_pretrained(model_path,local_files_only=True).eval())
model=stage('load.to_cuda_half',lambda:model.to('cuda').half());stage('load.sync',torch.cuda.synchronize)
report.update(dtype=str(next(model.parameters()).dtype),attentionImplementation=model.config._attn_implementation,blasLibrary=str(torch.backends.cuda.preferred_blas_library()),modelClass=type(model).__name__)
if args.cpu_mask and (model.config._attn_implementation!='sdpa'or model.config.is_decoder or model.config.output_attentions):raise ValueError('CPU all-ones mask probe requires non-decoder SDPA without attention output')
stream=torch.cuda.Stream()if args.side_stream else torch.cuda.current_stream()
report.update(sideStream=args.side_stream,streamHandle=stream.cuda_stream)
save()
with torch.no_grad(),torch.cuda.stream(stream):
 for index in range(args.runs):
  text=texts[index%len(texts)];begin=time.perf_counter();offset=len(report['stages']);save()
  inputs=stage('tokenize',lambda:tokenizer(text['text'],return_tensors='pt'))
  cpu_mask=args.cpu_mask and bool(torch.all(inputs['attention_mask']==1))
  inputs=stage('input_to_cuda',lambda:{k:(v if k=='attention_mask'and cpu_mask else v.to('cuda'))for k,v in inputs.items()})
  if args.runtime_state and index==0:
   from runtime_state import snapshot
   with(out/'runtime-state.json').open('x',encoding='utf8')as file:json.dump(snapshot(torch,model,inputs),file,indent=2)
  if args.sync:stage('sync.before',torch.cuda.synchronize)
  result=stage('forward.host',lambda:(model.base_model if args.encoder_only else model)(**inputs,output_hidden_states=True))
  if args.sync:stage('sync.after',torch.cuda.synchronize)
  selected=stage('selected_to_cpu',lambda:torch.cat(result['hidden_states'][-3:-2],-1)[0].cpu()[1:-1])
  feature=stage('phone_expand',lambda:torch.cat([selected[i].repeat(count,1)for i,count in enumerate(text['word2ph'])],dim=0).T)
  wall=(time.perf_counter()-begin)*1000;value=feature.numpy().copy()
  np.save(out/f'feature-{index}.npy',value)
  record=dict(index=index,text=text['text'],word2ph=text['word2ph'],inputs={k:list(v.shape)for k,v in inputs.items()},wallMs=wall,featureSha256=hashlib.sha256(value.tobytes()).hexdigest(),stages=report['stages'][offset:])
  if args.expected:
   reference=np.load(args.expected/f'feature-{index}.npy');delta=value.astype(np.float64)-reference.astype(np.float64)
   record['comparison']=dict(bitwise=bool(np.array_equal(value,reference)),maxAbs=float(np.abs(delta).max()),relativeRmse=float(np.sqrt(np.mean(delta**2))/max(1e-12,np.sqrt(np.mean(reference.astype(np.float64)**2)))))
  report['runs'].append(record);save()
report.update(complete=True,processScriptMs=(time.perf_counter()-started)*1000,torchAllocatedBytes=torch.cuda.memory_allocated(),torchReservedBytes=torch.cuda.memory_reserved())
if jit:
 report['jitActivity']=jit.finish()
 with(out/'jit.json').open('x',encoding='utf8')as file:json.dump(report['jitActivity'],file,indent=2)
save()
with(out/'report.json').open('x',encoding='utf8')as file:json.dump(report,file,indent=2,ensure_ascii=True)
print(json.dumps(dict(complete=True,wallMs=[r['wallMs']for r in report['runs']],encoderOnly=args.encoder_only,disableLt=args.disable_lt)))
