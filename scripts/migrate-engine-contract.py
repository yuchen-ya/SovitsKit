"""MIT. Explicit local-build attestation; never alters existing plans/manifests."""
import argparse,ast,hashlib,json,platform,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from trt_contract import engine_contract,exporter_hash

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--kind',choices=['gpt','sovits','speaker'],required=True)
parser.add_argument('--manifest',type=Path,required=True)
parser.add_argument('--config',type=Path,required=True)
parser.add_argument('--legacy-exporter',type=Path,required=True,help='Recorded source used for this known local build; only parsed, never executed')
parser.add_argument('--attest-built-on-this-windows-host',action='store_true',required=True)
args=parser.parse_args()
if platform.system()!='Windows':raise RuntimeError('This migration only attests known Windows local builds')
sidecar=Path(str(args.manifest)+'.contract-v2.json')
if sidecar.exists():raise FileExistsError(sidecar)
manifest=json.loads(args.manifest.read_text(encoding='utf8'))
if not manifest.get('validated') or 'engineContract' in manifest['identity']:raise RuntimeError('Expected a validated legacy manifest')
old=manifest['identity'];config=json.loads(args.config.read_text(encoding='utf-8-sig'));base=args.config.resolve().parent
def configured(path):return(base/path).resolve()
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb')as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def check(path,digest):
 if sha(path)!=digest:raise RuntimeError('Artifact/source hash mismatch: '+str(path))
def prepare_source(path):
 text=path.read_text(encoding='utf-8-sig');tree=ast.parse(text)
 function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare')
 return ast.get_source_segment(text,function)
module={'gpt':'trt_ar.py','sovits':'trt_sovits.py','speaker':'trt_speaker.py'}[args.kind]
current=Path(__file__).resolve().parents[1]/'python'/module
exporter=prepare_source(current)
if exporter_hash(exporter)!=exporter_hash(prepare_source(args.legacy_exporter)):raise RuntimeError('Exporter/build function changed; rebuild instead of migrating')
import tensorrt as trt
if old['tensorrt']!=trt.__version__:raise RuntimeError('TensorRT version changed; rebuild')
gpu=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=uuid,compute_cap,name','--format=csv,noheader,nounits'],text=True).strip().split(',')
uuid,capability,name=[x.strip()for x in gpu]
if uuid.removeprefix('GPU-')!=old['gpuUuid'].removeprefix('GPU-') or [int(x)for x in capability.split('.')]!=old['capability']:raise RuntimeError('GPU changed; rebuild')
source=configured(config['source'])/'GPT_SoVITS'
if args.kind=='gpt':
 check(configured(config['models']['gpt']),old['weights']);check(current.with_name('minimal_t2s.py'),old['implementation'])
 if old.get('maxLength')!=512 or old.get('graphVersion')!='fixed-mask-split-transformer-v1':raise RuntimeError('GPT profile/implementation changed')
elif args.kind=='sovits':
 check(configured(config['models']['sovits']),old['weights'])
 for file,digest in old['sources'].items():check(source/'module'/file,digest)
 if old.get('graphVersion')!='sovits-streaming-cores-v1':raise RuntimeError('SoVITS implementation changed')
else:
 check(source/'pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt',old['checkpointSha256'])
 for file,digest in old['sourceHashes'].items():check(source/'eres2net'/file,digest)
 if name!=old['gpu']:raise RuntimeError('Speaker GPU name changed')
if args.kind=='speaker':
 check(args.manifest.with_suffix('.plan'),manifest['planSha256']);check(args.manifest.with_suffix('.onnx'),manifest['onnxSha256'])
else:
 for file,digest in manifest['plans'].items():check(args.manifest.parent/file,digest)
 for name,module in manifest['modules'].items():check(args.manifest.parent/(name+'.onnx'),module['onnxSha256'])
proof=dict(legacyManifestSha256=sha(args.manifest),engineContract=engine_contract(args.kind,exporter),localBuildAttested=True,
 legacyExporterSha256=sha(args.legacy_exporter),artifactsRehashed=True,
 note='Explicit attestation of this previously measured local Windows build, not an inference of OS from a standard TensorRT plan')
with sidecar.open('x',encoding='utf8')as file:json.dump(proof,file,indent=2)
print(json.dumps(dict(migrated=True,sidecar=str(sidecar),gpuKernelExecution=False)))
