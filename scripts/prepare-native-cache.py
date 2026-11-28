"""MIT. Private native DLL reconstruction from cache files, never installed packages."""
import argparse,hashlib,json,os,shutil,struct
from pathlib import Path

parser=argparse.ArgumentParser();parser.add_argument('reference_conda_meta');parser.add_argument('prefix');args=parser.parse_args()
target=Path(args.prefix).resolve();destination=target/'Library/bin';destination.mkdir(parents=True,exist_ok=False)
metadir=Path(args.reference_conda_meta);packages={};dlls={}
for meta in metadir.glob('*.json'):
 data=json.loads(meta.read_text());cache=Path(data.get('link',{}).get('source',''))
 if not cache.is_dir():continue
 for file in data.get('files',[]):
  if file.startswith('Library/bin/') and file.lower().endswith('.dll'):
   dlls[Path(file).name.lower()]=(cache,file,data)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def imports(path):
 data=path.read_bytes();pe=struct.unpack_from('<I',data,0x3c)[0]
 if data[pe:pe+4]!=b'PE\0\0':raise ValueError('Not a PE DLL')
 sections=struct.unpack_from('<H',data,pe+6)[0];optional=pe+24;size=struct.unpack_from('<H',data,pe+20)[0];magic=struct.unpack_from('<H',data,optional)[0]
 directory=optional+(112 if magic==0x20b else 96);rva=struct.unpack_from('<I',data,directory+8)[0]
 layout=[]
 for i in range(sections):
  pos=optional+size+i*40;virtual,address,raw,offset=struct.unpack_from('<IIII',data,pos+8);layout.append((address,max(virtual,raw),offset))
 def locate(address):
  for start,length,offset in layout:
   if start<=address<start+length:return offset+address-start
  raise ValueError('Import RVA outside section')
 if not rva:return []
 pos=locate(rva);result=[]
 while True:
  fields=struct.unpack_from('<IIIII',data,pos)
  if not any(fields):break
  start=locate(fields[3]);end=data.index(b'\0',start);result.append(data[start:end].decode('ascii').lower());pos+=20
 return result

roots=[name for name,(cache,file,data)in dlls.items()if data['name']=='ffmpeg']
if not roots:raise RuntimeError('No FFmpeg cache roots')
pending=list(roots);seen=set();copied=[];system=[];missing=[]
while pending:
 name=pending.pop()
 if name in seen:continue
 seen.add(name)
 if name.startswith(('api-ms-','ext-ms-')):system.append(name);continue
 if name not in dlls:
  if (Path(os.environ['SystemRoot'])/'System32'/name).is_file():system.append(name);continue
  missing.append(name);continue
 cache,file,data=dlls[name];source=(cache/file).resolve()
 if not source.is_relative_to(cache.resolve())or not source.is_file():raise RuntimeError('Missing/escaped cache DLL '+name)
 paths=json.loads((cache/'info/paths.json').read_text())['paths'];record=next((r for r in paths if r['_path']==file),None)
 if not record or sha(source)!=record.get('sha256'):raise RuntimeError('Cached DLL does not match cached package path hash: '+name)
 dest=destination/Path(file).name
 with source.open('rb')as inp,dest.open('xb')as out:shutil.copyfileobj(inp,out)
 if sha(dest)!=record['sha256']:raise RuntimeError('Native copy changed')
 copied.append(dict(file=dest.relative_to(target).as_posix(),sha256=record['sha256'],bytes=dest.stat().st_size,package=data['name'],version=data['version'],build=data['build'],declaredLicense=data.get('license'),originalArchiveUrl=data.get('url'),originalArchiveSha256=data.get('sha256'),origin='extracted package cache; file verified against cached paths.json; original archive not present/rehash-unverified',redistributionApproved=False))
 if data['name']not in packages:
  packages[data['name']]=data
  licenses=cache/'info/licenses'
  if licenses.is_dir():shutil.copytree(licenses,target/'Library/notices'/data['name'])
 pending.extend(imports(dest))
report=dict(status='private local cache reconstruction; not native-source build or redistribution approval',files=copied,systemDependencies=sorted(system),missing=sorted(missing),packages=len(packages))
with (target/'native-cache-manifest.json').open('x',encoding='utf8')as f:json.dump(report,f,indent=2)
print(json.dumps(dict(dlls=len(copied),packages=len(packages),bytes=sum(f['bytes']for f in copied),missing=sorted(missing))))
if missing:raise RuntimeError('Native dependency closure incomplete; no installed-environment fallback was copied')
