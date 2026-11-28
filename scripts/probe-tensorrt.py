"""Real TensorRT SDK/RTX compatibility probe. Identity tensors only; NOT TTS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True)
args = parser.parse_args()
out = Path(args.out)
if out.with_suffix('.json').exists() or out.with_suffix('.plan').exists():
    raise RuntimeError('Refusing existing probe outputs')
out.parent.mkdir(parents=True, exist_ok=True)
handles=[]
for folder in [Path(sys.executable).parent / 'Lib/site-packages/torch/lib', Path(os.environ.get('CUDA_PATH','')) / 'bin']:
    if os.name == 'nt' and folder.is_dir(): handles.append(os.add_dll_directory(str(folder)))
import torch
import tensorrt as trt
device = torch.cuda.get_device_name()
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
x = network.add_input('input', trt.float32, (4,))
y = network.add_identity(x).get_output(0)
y.name='output'
network.mark_output(y)
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 64*1024*1024)
t0=time.perf_counter()
plan = builder.build_serialized_network(network, config)
build_ms=(time.perf_counter()-t0)*1000
if plan is None: raise RuntimeError('TensorRT build failed')
plan_bytes=bytes(plan)
out.with_suffix('.plan').write_bytes(plan_bytes)
t0=time.perf_counter()
runtime=trt.Runtime(logger)
engine=runtime.deserialize_cuda_engine(plan)
context=engine.create_execution_context()
load_ms=(time.perf_counter()-t0)*1000
inp=torch.tensor([1.,2.,3.,4.],device='cuda')
result=torch.empty_like(inp)
context.set_tensor_address('input',inp.data_ptr())
context.set_tensor_address('output',result.data_ptr())
stream=torch.cuda.current_stream()
latencies=[]
for i in range(101):
    torch.cuda.synchronize()
    start=time.perf_counter()
    if not context.execute_async_v3(stream.cuda_stream): raise RuntimeError('TensorRT execution failed')
    stream.synchronize()
    latencies.append((time.perf_counter()-start)*1000)
torch.testing.assert_close(inp,result,rtol=0,atol=0)
report=dict(kind='TensorRT-SDK-identity-probe-NOT-TTS',pid=os.getpid(),python=sys.version,executable=sys.executable,tensorrt=trt.__version__,torch=torch.__version__,torchCuda=torch.version.cuda,device=device,capability=list(torch.cuda.get_device_capability()),buildMs=build_ms,loadMs=load_ms,firstExecutionMs=latencies[0],warmMedianMs=sorted(latencies[1:])[50],warmRuns=100,planBytes=len(plan_bytes),planSha256=hashlib.sha256(plan_bytes).hexdigest(),passed=True,note='This verifies existing SDK/driver compatibility only. No voice model was exported or inferred with TensorRT.')
out.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
