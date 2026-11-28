"""Prepare private, validated TensorRT SoVITS acoustic encoder and fused flow-decoder engines. Input is a config JSON line."""
import contextlib
import json
import os
from pathlib import Path
import sys
from native_paths import add_dll_directories

config=json.loads(sys.stdin.readline())
sys.argv[1]=str(Path(sys.argv[1]).resolve())
capture=str(Path(sys.argv[2]).resolve()) if len(sys.argv)>2 else None
out=Path(sys.argv[1])
if out.exists(): raise RuntimeError('Refusing existing SoVITS engine directory')
if any(p.exists() for p in [out,out.with_suffix('.onnx'),out.with_suffix('.json'),out.with_suffix('.start.json')]):
    raise RuntimeError('Refusing existing engine, ONNX, manifest or preparation marker')
out.parent.mkdir(parents=True,exist_ok=True)
with open(out.with_suffix('.start.json'),'x',encoding='utf8') as f:
    json.dump(dict(runtime=dict(pid=os.getpid(),executable=sys.executable)),f)
os.chdir(config['source'])
sys.path[:0]=[config['source'],str(Path(config['source'])/'GPT_SoVITS')]
handles=add_dll_directories()
with contextlib.redirect_stdout(sys.stderr):
    from trt_sovits import prepare
    report=prepare(config,sys.argv[1],capture)
report['runtime']=dict(pid=os.getpid(),executable=sys.executable)
# Manifest is written inside the newly created engine directory
print(json.dumps(report,indent=2))
