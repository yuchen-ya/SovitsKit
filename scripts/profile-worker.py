"""MIT. Feed a private protocol file to the unchanged worker under an external profiler."""
import sys,runpy,argparse,json
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('protocol',type=Path);parser.add_argument('--jit-library',type=Path);parser.add_argument('--jit-out',type=Path);parser.add_argument('--runtime-state',type=Path)
args=parser.parse_args();protocol=args.protocol.resolve();worker=Path(__file__).resolve().parents[1]/'python/worker.py'
if args.jit_out:args.jit_out=args.jit_out.resolve()
sys.path.insert(0,str(worker.parent));sys.argv=[str(worker)]
if args.runtime_state:
 from runtime_state import snapshot
 import startup_profile,functools
 state_capture=args.runtime_state.resolve().open('x',encoding='utf8');install_original=startup_profile.install_components
 def install_with_snapshot(tts,upstream):
  install_original(tts,upstream);forward=tts.bert_model.forward;captured=False
  @functools.wraps(forward)
  def observed(*pos,**kwargs):
   nonlocal captured
   if not captured:
    captured=True;json.dump(snapshot(sys.modules['torch'],tts.bert_model,kwargs),state_capture,indent=2);state_capture.flush()
   return forward(*pos,**kwargs)
  tts.bert_model.forward=observed
 startup_profile.install_components=install_with_snapshot
jit=None
if args.jit_library:
 if not args.jit_out or args.jit_out.exists():raise ValueError('Direct JIT capture requires an exclusive new --jit-out')
 capture=args.jit_out.open('x',encoding='utf8')
 from cupti_jit import Activity
 import startup_profile,atexit
 jit=Activity(args.jit_library);jit.start();atexit.register(jit.finish);startup_profile._cupti_clock=jit.timestamp
try:
 with protocol.open(encoding='utf8')as stream:
  sys.stdin=stream;runpy.run_path(str(worker),run_name='__main__')
finally:
 if args.runtime_state:state_capture.close()
 if jit:
  startup_profile._cupti_clock=None
  try:json.dump(jit.finish(),capture,indent=2)
  finally:capture.close()
