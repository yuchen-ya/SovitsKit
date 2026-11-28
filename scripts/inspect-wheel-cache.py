"""MIT. Read only wheel METADATA in pip's artifact cache; no package imports."""
import argparse,hashlib,json,re,zipfile
from pathlib import Path

def canonical(name):return re.sub(r'[-_.]+','-',name).lower()
parser=argparse.ArgumentParser();parser.add_argument('cache');parser.add_argument('constraints');parser.add_argument('output');args=parser.parse_args()
versions={canonical(line.split('==')[0]):{line.split('==')[1]} for line in Path(args.constraints).read_text().splitlines() if line and not line.startswith('#')}
for name in ['torch','torchaudio']:versions[name]={'2.9.1','2.9.1+cpu','2.9.1+cu128'}
versions['torchvision']={'0.24.1','0.24.1+cpu','0.24.1+cu128'}
for name in ['onnxruntime','onnxruntime-gpu']:versions[name]={'1.23.2'}
for name in ['tensorrt','tensorrt-cu13','tensorrt-cu13-libs','tensorrt-cu13-bindings']:versions[name]={'10.16.1.11'}
versions['onnx']={'1.21.0'}
records=[];cache=Path(args.cache)
for path in [*cache.glob('http-v2/**/*.body'),*cache.glob('wheels/**/*.whl')]:
    try:
        with path.open('rb') as f:
            if f.read(4)!=b'PK\x03\x04':continue
        with zipfile.ZipFile(path) as z:
            candidates=[n for n in z.namelist() if n.endswith('.dist-info/METADATA')]
            if len(candidates)!=1:continue
            data=z.read(candidates[0]).decode('utf8');name=re.search(r'^Name: (.+)$',data,re.M).group(1).strip();version=re.search(r'^Version: (.+)$',data,re.M).group(1).strip()
            if version not in versions.get(canonical(name),set()):continue
            record=dict(name=name,version=version,path=str(path),bytes=path.stat().st_size,distInfo=candidates[0].split('/')[0])
            digest=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
            record['sha256']=digest.hexdigest();records.append(record)
    except (OSError,zipfile.BadZipFile,AttributeError,UnicodeError):continue
out=Path(args.output)
with out.open('x',encoding='utf8')as f:json.dump(dict(scope='matching dependency wheel metadata only; no implementation read or package import',files=records),f,indent=2)
print(json.dumps(dict(wheels=len(records),bytes=sum(r['bytes']for r in records),packages=[r['name']+'=='+r['version']for r in records])))
