"""Prepare a private, validated TensorRT speaker engine. Input is a config JSON line."""
import contextlib
import json
import os
from pathlib import Path
import sys
from native_paths import add_dll_directories

config=json.loads(sys.stdin.readline())
out=Path(sys.argv[1])
if any(p.exists() for p in [out,out.with_suffix('.onnx'),out.with_suffix('.json'),out.with_suffix('.start.json')]):
    raise RuntimeError('Refusing existing engine, ONNX, manifest or preparation marker')
out.parent.mkdir(parents=True,exist_ok=True)
with open(out.with_suffix('.start.json'),'x',encoding='utf8') as f:
    json.dump(dict(runtime=dict(pid=os.getpid(),executable=sys.executable)),f)
os.chdir(config['source'])
sys.path[:0]=[config['source'],str(Path(config['source'])/'GPT_SoVITS')]
handles=add_dll_directories()
with contextlib.redirect_stdout(sys.stderr):
    from trt_speaker import prepare
    report=prepare(config,sys.argv[1])
report['runtime']=dict(pid=os.getpid(),executable=sys.executable)
Path(sys.argv[1]).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
