"""MIT. Metadata-only package preflight; no model/GPU load and no installation."""
import argparse
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parent.parent/'requirements'
MODULES={'torch':'torch','torchaudio':'torchaudio','onnxruntime':'onnxruntime','onnxruntime-gpu':'onnxruntime','ffmpeg-python':'ffmpeg','pytorch-lightning':'pytorch_lightning','PyYAML':'yaml','OpenCC':'opencc','x-transformers':'x_transformers','jieba_fast':'jieba_fast','split-lang':'split_lang','fast-langdetect':'fast_langdetect','fasttext-predict':'fasttext','tensorrt':'tensorrt','tensorrt-cu13':'tensorrt','onnx':'onnx'}

def parse(path,seen=None):
    seen=set() if seen is None else seen
    path=path.resolve()
    if path in seen:return {},{}
    if not path.is_relative_to(ROOT.resolve()):raise ValueError('Requirement include escapes package')
    seen.add(path);required={};constraints={}
    for raw in path.read_text(encoding='utf8').splitlines():
        line=raw.split('#',1)[0].strip()
        if not line:continue
        if line.startswith(('-r ','-c ')):
            r,c=parse(path.parent/line[3:].strip(),seen)
            if line.startswith('-r '):required.update(r)
            else:constraints.update(r)
            constraints.update(c)
        else:
            name,_,version=line.partition('==');required[name]=version or None
    return required,constraints

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=['cpu','cuda128','trt-cu13'],default='cpu')
    parser.add_argument('--strict',action='store_true',help='Also fail on unknown metadata or untested versions')
    args=parser.parse_args();required,constraints=parse(ROOT/(args.profile+'.txt'))
    results=[]
    for name,version in required.items():
        expected=version or constraints.get(name);actual_name=name;actual=None
        try:actual=metadata.version(name)
        except metadata.PackageNotFoundError:
            if name=='onnxruntime' and args.profile=='cpu':
                try:actual=metadata.version('onnxruntime-gpu');actual_name='onnxruntime-gpu'
                except metadata.PackageNotFoundError:pass
        module=MODULES.get(name,name.replace('-','_'))
        available=importlib.util.find_spec(module) is not None
        # Public version pins deliberately accept cpu/cu128 local wheel suffixes for CPU.
        matched=actual is not None and (not expected or actual==expected or ('+' not in expected and actual.split('+')[0]==expected))
        results.append(dict(name=name,installedDistribution=actual_name,expected=expected,actual=actual,available=available,referenceVersionMatched=matched))
    installed=[name for name in ['onnxruntime','onnxruntime-gpu'] if any(d.metadata.get('Name','').lower().replace('_','-')==name for d in metadata.distributions())]
    reference_platform=sys.platform=='win32' and platform.machine().lower() in ['amd64','x86_64'] and sys.version_info[:2]==(3,11) and sys.version_info[:3]>=(3,11,18)
    ok=all(r['available'] and (r['referenceVersionMatched'] or not args.strict) for r in results) and len(installed)<=1 and (reference_platform or not args.strict)
    output=dict(ok=ok,profile=args.profile,platform=platform.system(),architecture=platform.machine(),python=platform.python_version(),minimumReferencePython='3.11.18',referencePlatformMatched=reference_platform,gpuProbed=False,modelLoaded=False,checks=results,conflictingOrtDistributions=installed if len(installed)>1 else [],notes=['Metadata/module-layout preflight only; use doctor and real CPU/CUDA synthesis for runtime acceptance.','Unknown versions are explicitly unverified; --strict rejects them.','CPU-only and CUDA-wheel CPU execution were both validated with the reference voice; this command alone is not neural acceptance.'])
    print(json.dumps(output,indent=2));return 0 if ok else 1

if __name__=='__main__':sys.exit(main())
