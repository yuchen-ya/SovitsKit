"""MIT bridge to the Apache-2.0 ERes2NetV2 network and NVIDIA TensorRT.
Only forward3 (fbank -> speaker features) runs in TRT; preprocessing stays Torch.
"""
import hashlib
import json
from pathlib import Path
import time
import sys

import torch
from trt_contract import engine_contract, validate_identity, CacheCompatibilityError, guarded_initialization

def logger():
    import tensorrt as trt
    class StderrLogger(trt.ILogger):
        def __init__(self): super().__init__()
        def log(self,severity,message):
            if severity<=trt.ILogger.Severity.WARNING:
                print(f'[TensorRT] {message}',file=sys.stderr,flush=True)
    return StderrLogger()

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def identity(source):
    import tensorrt as trt
    root=Path(source)/'GPT_SoVITS'
    files=['ERes2NetV2.py','fusion.py','pooling_layers.py']
    return dict(engineContract=engine_contract('speaker',prepare),checkpointSha256=sha256(root/'pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt'),sourceHashes={n:sha256(root/'eres2net'/n) for n in files},tensorrt=trt.__version__,gpuUuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','unknown')),gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()))

@guarded_initialization
class TensorRtSpeaker:
    def __init__(self, plan_path, source, fallback, validate_manifest=True):
        import tensorrt as trt
        self.fallback=fallback
        self.calls=0
        self.fallback_calls=0
        self.fallback_reason=None
        self.logger=logger()
        plan=Path(plan_path)
        self.manifest=json.loads(plan.with_suffix('.json').read_text(encoding='utf8'))
        if validate_manifest:
            expected=identity(source)
            validate_identity(plan.with_suffix('.json'),self.manifest,expected)
        if sha256(plan) != self.manifest['planSha256']: raise CacheCompatibilityError('TRT speaker plan checksum mismatch; rebuild locally')
        self.runtime=trt.Runtime(self.logger)
        self.engine=self.runtime.deserialize_cuda_engine(plan.read_bytes())
        if self.engine is None: raise RuntimeError('Cannot deserialize TRT speaker engine')
        self.context=self.engine.create_execution_context()
        if self.context is None: raise RuntimeError('Cannot create TRT speaker execution context')
        self.output=None

    def forward3(self, features):
        shape=tuple(features.shape)
        low,high=self.manifest['framesRange']
        if len(shape)!=3 or shape[0]!=1 or shape[2]!=80 or not low<=shape[1]<=high or features.dtype!=torch.float16 or not features.is_cuda:
            self.fallback_calls+=1
            self.fallback_reason='Speaker input outside validated TRT shape/dtype; PyTorch used'
            return self.fallback.forward3(features)
        x=features.contiguous()
        if not self.context.set_input_shape('features',shape): raise RuntimeError('TRT speaker rejected input shape')
        out_shape=tuple(self.context.get_tensor_shape('embedding'))
        if any(n<1 for n in out_shape): raise RuntimeError('Unresolved TRT speaker output shape')
        if self.output is None or tuple(self.output.shape)!=out_shape:
            self.output=torch.empty(out_shape,device=features.device,dtype=torch.float16)
        self.context.set_tensor_address('features',x.data_ptr())
        self.context.set_tensor_address('embedding',self.output.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream): raise RuntimeError('TRT speaker execution failed')
        self.calls+=1
        # Distinct tensors are required when upstream holds embeddings for multiple references.
        return self.output.clone()

def prepare(config, plan_path):
    import tensorrt as trt
    import torchaudio
    import soundfile
    import onnx
    from sv import SV
    import kaldi
    plan=Path(plan_path)
    manifest_path=plan.with_suffix('.json')
    if any(p.exists() for p in [plan,manifest_path,plan.with_suffix('.onnx')]): raise RuntimeError('Refusing existing TRT speaker outputs, including ONNX')
    plan.parent.mkdir(parents=True,exist_ok=True)
    model=SV('cuda',True).embedding_model.eval()
    audio,sr=soundfile.read(config['reference']['audio'],dtype='float32',always_2d=True)
    wav=torch.from_numpy(audio.T.copy()).mean(0,keepdim=True)
    wav=torchaudio.functional.resample(wav,sr,16000).cuda().half()
    feat=torch.stack([kaldi.fbank(w.unsqueeze(0),num_mel_bins=80,sample_frequency=16000,dither=0) for w in wav])
    class Export(torch.nn.Module):
        def __init__(self,m): super().__init__(); self.model=m
        def forward(self,x): return self.model.forward3(x)
    wrapped=Export(model).eval()
    onnx_path=plan.with_suffix('.onnx')
    start=time.perf_counter()
    with open(onnx_path,'xb') as f:
        torch.onnx.export(wrapped,(feat,),f,input_names=['features'],output_names=['embedding'],dynamic_axes={'features':{1:'frames'}},opset_version=17,dynamo=False)
    onnx.checker.check_model(str(onnx_path))
    export_ms=(time.perf_counter()-start)*1000
    log=logger()
    builder=trt.Builder(log)
    network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser=trt.OnnxParser(network,log)
    if not parser.parse(onnx_path.read_bytes()): raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    build_config=builder.create_builder_config()
    build_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,256*1024*1024)
    profile=builder.create_optimization_profile()
    profile.set_shape('features',(1,64,80),tuple(feat.shape),(1,1024,80))
    build_config.add_optimization_profile(profile)
    start=time.perf_counter()
    serialized=builder.build_serialized_network(network,build_config)
    build_ms=(time.perf_counter()-start)*1000
    if serialized is None: raise RuntimeError('TRT speaker engine build failed')
    with open(plan,'xb') as f: f.write(bytes(serialized))
    manifest=dict(kind='ERes2NetV2-forward3-real-speaker-encoder',identity=identity(config['source']),validated=False,precision='float16-strongly-typed',framesRange=[64,1024],optShape=list(feat.shape),planSha256=sha256(plan),onnxSha256=sha256(onnx_path),exportMs=export_ms,buildMs=build_ms)
    with open(manifest_path,'x',encoding='utf8') as f: json.dump(manifest,f,indent=2)
    start=time.perf_counter()
    runner=TensorRtSpeaker(plan,config['source'],model,validate_manifest=False)
    load_ms=(time.perf_counter()-start)*1000
    comparisons=[]
    with torch.inference_mode():
        for frames in sorted(set([100,feat.shape[1],900])):
            x=feat.repeat(1,(frames+feat.shape[1]-1)//feat.shape[1],1)[:,:frames].contiguous()
            expected=model.forward3(x).float()
            actual=runner.forward3(x).float()
            torch.cuda.synchronize()
            error=(actual-expected).abs()
            cosine=torch.nn.functional.cosine_similarity(expected,actual).min().item()
            relative_rmse=((actual-expected).square().mean().sqrt()/expected.square().mean().sqrt().clamp_min(1e-6)).item()
            passed=bool(torch.isfinite(actual).all() and cosine>=0.999 and relative_rmse<=0.01)
            comparisons.append(dict(frames=frames,maxAbs=error.max().item(),relativeRmse=relative_rmse,cosine=cosine,passed=passed))
            if not passed: raise RuntimeError('TRT speaker numeric validation failed; engine remains unvalidated')
        timings={}
        for name,fn in [('torch',model.forward3),('tensorrt',runner.forward3)]:
            samples=[]
            for i in range(21):
                torch.cuda.synchronize(); start=time.perf_counter(); fn(feat); torch.cuda.synchronize(); samples.append((time.perf_counter()-start)*1000)
            timings[name]=dict(firstMs=samples[0],warmMedianMs=sorted(samples[1:])[10],warmRuns=20)
    manifest.update(validated=True,loadMs=load_ms,comparisons=comparisons,timings=timings,coverage='speaker encoder forward3 only; Kaldi, GPT, SoVITS, BERT and HuBERT remain PyTorch')
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest
