"""MIT. Opt-in immutable reference features; target text and models are never cached."""
import hashlib,json,platform,random,time
import importlib.metadata as metadata
from pathlib import Path
import numpy as np
import torch

FIELDS=('prompt_semantic','refer_spec','raw_audio','raw_sr')
OPTIONAL_FIELDS=('sv_emb','ge','ge512')
LIMIT=64*1024*1024

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb')as file:
  for block in iter(lambda:file.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def identity(config,audio):
 root=Path(config['source'])/'GPT_SoVITS';hubert=Path(config['models']['hubert'])
 hubert_files=[p for p in sorted(hubert.iterdir())if p.is_file()and p.suffix in ['.bin','.safetensors','.json']]
 if not any(p.suffix in ['.bin','.safetensors']for p in hubert_files):raise ValueError('HuBERT weights missing from cache fingerprint')
 files=[root/'TTS_infer_pack/TTS.py',root/'feature_extractor/cnhubert.py',Path(__file__),Path(__file__).with_name('reference_audio.py')]+sorted((root/'module').rglob('*.py'))
 versions={}
 for name in ['torch','torchaudio','numpy','librosa','resampy','soundfile','transformers']:
  versions[name]=metadata.version(name)
 return dict(schema=1,audio=sha(audio),sovits=sha(config['models']['sovits']),
  hubert={p.name:sha(p)for p in hubert_files},
  implementation={str(p.relative_to(root))if p.is_relative_to(root)else p.name:sha(p)for p in files},versions=versions,
  os=platform.system(),architecture=platform.machine().lower(),device=config['device'],precision='float16'if config['device']=='cuda'else'float32',
  gpuUuid=str(torch.cuda.get_device_properties(0).uuid)if config['device']=='cuda'else None,
  policy=dict(matmulPrecision=torch.get_float32_matmul_precision(),matmulTf32=torch.backends.cuda.matmul.allow_tf32,cudnnTf32=torch.backends.cudnn.allow_tf32,cudnnVersion=torch.backends.cudnn.version(),deterministic=torch.are_deterministic_algorithms_enabled(),cudnnDeterministic=torch.backends.cudnn.deterministic,cudnnBenchmark=torch.backends.cudnn.benchmark))

def map_tensors(value,fn):
 if torch.is_tensor(value):return fn(value)
 if isinstance(value,dict):return{k:map_tensors(v,fn)for k,v in value.items()}
 if isinstance(value,list):return[map_tensors(v,fn)for v in value]
 if isinstance(value,tuple):return tuple(map_tensors(v,fn)for v in value)
 if value is None or type(value)in[int,float,str,bool]:return value
 raise TypeError('Unexpected reference feature type')

def equal(a,b):
 if torch.is_tensor(a):return torch.is_tensor(b)and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict)and a.keys()==b.keys()and all(equal(a[k],b[k])for k in a)
 if isinstance(a,(list,tuple)):return type(a)is type(b)and len(a)==len(b)and all(equal(x,y)for x,y in zip(a,b))
 return a==b

def rng_state(cuda):
 return(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state()if cuda else None)

def rng_equal(a,b):
 return a[0]==b[0]and a[1][0]==b[1][0]and np.array_equal(a[1][1],b[1][1])and a[1][2:]==b[1][2:]and torch.equal(a[2],b[2])and(a[3]is None or torch.equal(a[3],b[3]))

def inference_state_ready(tts):
 # A lazy VQ initializer would mutate weights, so its features cannot replace that work.
 for root in [getattr(getattr(tts,'cnhuhbert_model',None),'model',None),getattr(tts,'vits_model',None)]:
  if root is None:continue
  for module in root.modules():
   if module.training:return False
   if hasattr(module,'inited')and not bool(module.inited.item()):return False
 return True

def _torch_device(device):
 return 'cpu'if str(device)=='igpu'else device

def probe_reference_cache(directory,config,audio,identity_fn=None):
 """Pre-load cache validation before loading heavy reference models (HuBERT/ERes2Net)."""
 directory=Path(directory);manifest=directory/'manifest.json';features=directory/'features.pt'
 if not directory.is_dir()or not manifest.is_file()or not features.is_file():
  return dict(valid=False,hasSvEmb=False,reason='Reference cache files missing')
 try:
  expected=(identity_fn or identity)(config,audio)
  data=json.loads(manifest.read_text(encoding='utf8'))
  recorded=data.get('identity')
  if not isinstance(recorded,dict)or not data.get('nonCpuRngUnchanged')or not data.get('roundTripExact'):
   return dict(valid=False,hasSvEmb=False,reason='Reference cache manifest unvalidated')
  recorded_base={k:v for k,v in recorded.items()if k!='torchCpuRngBeforeSha256'}
  if recorded_base!=expected:
   return dict(valid=False,hasSvEmb=False,reason='Reference cache identity mismatch')
  if features.stat().st_size>LIMIT or sha(features)!=data.get('featuresSha256'):
   return dict(valid=False,hasSvEmb=False,reason='Reference cache checksum/size mismatch')
  fields=data.get('fields')
  if isinstance(fields,list):
   has_sv='sv_emb'in fields
  else:
   payload=torch.load(features,map_location='cpu',weights_only=True)
   has_sv='sv_emb'in payload
  return dict(valid=True,hasSvEmb=bool(has_sv),reason=None)
 except MemoryError:raise
 except Exception as error:
  return dict(valid=False,hasSvEmb=False,reason=str(error))

class ReferenceFeatures:
 def __init__(self,tts,directory,device,identity_fn):
  self.tts=tts;self.directory=Path(directory);self.device=device;self.torch_device=_torch_device(device);self.identity_fn=identity_fn;self.original=tts.set_ref_audio;self.active=False
  self.begin_request();tts.set_ref_audio=self.prepare
 def begin_request(self):
  self.stats=dict(status='session-reuse'if self.active else'pending',identityMs=0.,buildMs=0.,loadMs=0.,reason=None)
 def prepare(self,audio):
  started=time.perf_counter()
  try:key=self.identity_fn(audio)
  except MemoryError:raise
  except Exception as error:
   self.stats.update(status='bypass',reason=str(error));self.original(audio);self.active=True;return
  self.stats['identityMs']=(time.perf_counter()-started)*1000
  if not inference_state_ready(self.tts):
   self.stats.update(status='bypass',reason='Reference model is training or has lazy mutable initialization');self.original(audio);self.active=True;return
  before=rng_state(self.device=='cuda')
  key={**key,'torchCpuRngBeforeSha256':hashlib.sha256(before[2].numpy().tobytes()).hexdigest()}
  existed=self.directory.exists();manifest=self.directory/'manifest.json';features=self.directory/'features.pt'
  if existed:
   started=time.perf_counter()
   payload=None
   try:
    data=json.loads(manifest.read_text(encoding='utf8'))
    if data.get('identity')!=key or not data.get('nonCpuRngUnchanged')or not data.get('roundTripExact'):raise ValueError('Reference cache identity/validation mismatch')
    if features.stat().st_size>LIMIT or sha(features)!=data['featuresSha256']:raise ValueError('Reference cache checksum/size mismatch')
    payload=torch.load(features,map_location='cpu',weights_only=True)
    required=set(FIELDS)|{'torchCpuRngAfter'}
    allowed=required|set(OPTIONAL_FIELDS)
    if not (required<=set(payload)<=allowed):raise ValueError('Reference cache fields mismatch')
   except MemoryError:raise
   except Exception as error:self.stats.update(status='rejected',reason=str(error))
   else:
    # GPU allocation/runtime failures are fatal, never hidden by an optional-cache fallback.
    loaded_keys=[k for k in FIELDS if k in payload]+[k for k in OPTIONAL_FIELDS if k in payload]
    current=map_tensors({k:payload[k]for k in loaded_keys},lambda t:t.to(self.torch_device))
    self.tts.prompt_cache.update(current,ref_audio_path=audio)
    torch.set_rng_state(payload['torchCpuRngAfter'])
    self.stats.update(status='hit',loadMs=(time.perf_counter()-started)*1000);self.active=True;return
  self.original(audio);self.active=True;after=rng_state(self.device=='cuda')
  if existed:return  # Never overwrite an existing or foreign artifact directory.
  if not rng_equal((before[0],before[1],after[2],before[3]),after):
   self.stats.update(status='bypass',reason='Reference changed non-CPU RNG; cache not written');return
  started=time.perf_counter()
  try:
   to_save={k:self.tts.prompt_cache[k]for k in FIELDS}
   for opt_key in OPTIONAL_FIELDS:
    if opt_key in self.tts.prompt_cache and self.tts.prompt_cache[opt_key] is not None:
     to_save[opt_key]=self.tts.prompt_cache[opt_key]
   payload=map_tensors(to_save,lambda t:t.detach().cpu().clone())
   payload['torchCpuRngAfter']=after[2]
   self.directory.mkdir(parents=True,exist_ok=False)
   with features.open('xb')as file:torch.save(payload,file)
   if features.stat().st_size>LIMIT:raise ValueError('Reference cache exceeds bounded artifact size')
   if not equal(payload,torch.load(features,map_location='cpu',weights_only=True)):raise ValueError('Reference serialization changed values')
   data=dict(identity=key,featuresSha256=sha(features),nonCpuRngUnchanged=True,roundTripExact=True,bytes=features.stat().st_size,fields=sorted(payload.keys()))
   with manifest.open('x',encoding='utf8')as file:json.dump(data,file,indent=2)
   self.stats.update(status='built')
  except MemoryError:raise
  except Exception as error:self.stats.update(status='bypass',reason=str(error))
  self.stats['buildMs']=(time.perf_counter()-started)*1000
