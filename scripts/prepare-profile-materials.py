"""MIT. Official input plans and bounded private materialization; never installs."""
import argparse,concurrent.futures,hashlib,json,os,shutil,ssl,time,urllib.request
from pathlib import Path
from urllib.parse import urlparse
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename
parser=argparse.ArgumentParser()
for name in ['audit','cache','out']:parser.add_argument(name)
parser.add_argument('--profile',choices=['cpu','cuda128','trt-cu13'],default='cpu')
parser.add_argument('--nvidia-libs-catalogue');parser.add_argument('--reuse-house')
parser.add_argument('--materialize',action='store_true');parser.add_argument('--resume-verified',action='store_true')
parser.add_argument('--plan-name',default='plan.json');parser.add_argument('--max-download-bytes',type=int,default=0)
parser.add_argument('--max-artifact-bytes',type=int,default=120_000_000);parser.add_argument('--max-download-seconds',type=int,default=1800)
parser.add_argument('--ca-bundle',help='Explicit trusted PEM CA bundle; TLS/hostname verification stays enabled')
args=parser.parse_args()
context=ssl.create_default_context(cafile=args.ca_bundle)if args.ca_bundle else None
if Path(args.plan_name).name!=args.plan_name:raise RuntimeError('Plan name must stay inside output')
out=Path(args.out);plan_path=out/args.plan_name
ALLOWED={'files.pythonhosted.org','download.pytorch.org','download-r2.pytorch.org','pypi.nvidia.com'}
def official(url):
 p=urlparse(url)
 if p.scheme!='https'or p.hostname not in ALLOWED:raise RuntimeError('Nonofficial artifact URL')
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
if not args.materialize:
 out.mkdir(parents=True,exist_ok=False);audit=json.loads(Path(args.audit).read_text());cache=json.loads(Path(args.cache).read_text());cached={r['sha256']:r for r in cache['files']}
 profile=audit['profiles'][args.profile]
 if profile['missing']or profile['conflicts']:raise RuntimeError('Unresolved official dependency metadata')
 entries=[dict(e)for e in profile['artifacts']]
 if args.nvidia_libs_catalogue:
  candidates=json.loads(Path(args.nvidia_libs_catalogue).read_text())['artifacts']
  if len(candidates)!=1:raise RuntimeError('Expected exact NVIDIA libs wheel')
  for i,e in enumerate(entries):
   if e['name']=='tensorrt-cu13-libs':entries[i]={**e,**candidates[0],'kind':'bdist_wheel','source':'official NVIDIA wheel; PyPI sdist is a downloader stub'}
 for name,version in [('setuptools','80.9.0'),('wheel','0.45.1')]:
  with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=25,context=context)as r:data=json.load(r)
  wheels=[f for f in data['urls']if f['packagetype']=='bdist_wheel'and set(sys_tags())&parse_wheel_filename(f['filename'])[3]]
  if len(wheels)!=1:raise RuntimeError('Ambiguous build wheel '+name)
  w=wheels[0];entries.append(dict(name=name,version=version,filename=w['filename'],url=w['url'],bytes=w['size'],sha256=w['digests']['sha256'],kind='bdist_wheel',role='source-build-tool'))
 unique={}
 for e in entries:
  if e['filename']in unique and unique[e['filename']]['sha256']!=e['sha256']:raise RuntimeError('Artifact filename collision')
  unique[e['filename']]=e
 entries=list(unique.values())
 for e in entries:
  if Path(e['filename']).name!=e['filename']or any(c in e['filename']for c in ['\\','/',':']):raise RuntimeError('Unsafe artifact filename')
  official(e['url']);e['cachePath']=cached.get(e['sha256'],{}).get('path')
  if args.reuse_house:
   candidate=Path(args.reuse_house)/e['filename']
   if candidate.is_file()and candidate.stat().st_size==e['bytes']and digest(candidate)==e['sha256']:e['cachePath']=str(candidate.resolve())
 plan=dict(profile=args.profile,status='official input-artifact hashes; source compilation/native DLLs separate',files=entries,totalBytes=sum(e['bytes']for e in entries),cacheBytes=sum(e['bytes']for e in entries if e['cachePath']),downloadBytes=sum(e['bytes']for e in entries if not e['cachePath']))
 plan_path.write_text(json.dumps(plan,indent=2)+'\n')
else:
 plan=json.loads(plan_path.read_text());started=time.monotonic()
 if plan['downloadBytes']>args.max_download_bytes:raise RuntimeError('Download budget exceeds explicit bound')
 if shutil.disk_usage(out).free < plan['downloadBytes']+8_000_000_000:raise RuntimeError('Insufficient free space plus safety margin')
 house=out/'wheelhouse';house.mkdir(exist_ok=args.resume_verified)
 def materialize(e):
  dest=house/e['filename'];partial=dest.with_name(dest.name+'.part');begin=time.monotonic();downloaded=0;source='cache'
  if dest.exists():
   if not args.resume_verified or dest.stat().st_size!=e['bytes']or digest(dest)!=e['sha256']:raise RuntimeError('Existing material differs; never overwrite: '+str(dest))
   return dict(name=e['name'],source='verified-resume',downloadedBytes=0,elapsedSeconds=time.monotonic()-begin)
  if partial.exists():raise RuntimeError('Interrupted partial exists; inspect rather than restart: '+str(partial))
  if e['cachePath']:
   if digest(e['cachePath'])!=e['sha256']:raise RuntimeError('Cache changed')
   try:os.link(e['cachePath'],dest);source='verified-cache-hardlink'
   except OSError:shutil.copyfile(e['cachePath'],dest);source='verified-cache-copy'
  else:
   official(e['url']);source='official-download'
   if e['bytes']>args.max_artifact_bytes:raise RuntimeError('Per-artifact download guard')
   last=begin
   with urllib.request.urlopen(e['url'],timeout=60,context=context)as r,partial.open('xb')as f:
    official(r.geturl())
    for block in iter(lambda:r.read(4*1024*1024),b''):
     now=time.monotonic();downloaded+=len(block)
     if downloaded>e['bytes']or now-begin>args.max_download_seconds:raise RuntimeError('Declared size or time limit exceeded')
     f.write(block)
     if now-last>=10:print(json.dumps(dict(progress=e['name'],bytes=downloaded,total=e['bytes'],seconds=round(now-begin,1))),flush=True);last=now
   if downloaded!=e['bytes']or digest(partial)!=e['sha256']:raise RuntimeError('Artifact size/hash mismatch: '+e['name'])
   partial.rename(dest)
  if dest.stat().st_size!=e['bytes']or digest(dest)!=e['sha256']:raise RuntimeError('Material hash mismatch')
  result=dict(name=e['name'],source=source,downloadedBytes=downloaded,elapsedSeconds=time.monotonic()-begin,sha256=e['sha256'])
  (out/(e['filename']+'.receipt.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);return result
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:receipts=list(pool.map(materialize,plan['files']))
 (out/'materialized.json').write_text(json.dumps(dict(verified=True,files=len(plan['files']),bytes=plan['totalBytes'],actualDownloadedBytes=sum(r['downloadedBytes']for r in receipts),elapsedSeconds=time.monotonic()-started,receipts=receipts),indent=2)+'\n')
print(json.dumps({k:v for k,v in plan.items()if k!='files'}),flush=True)
