"""MIT. Read existing process/library/context state; never initialize, warm or synchronize CUDA."""
import ctypes as C,os,sys,time
from pathlib import Path
ENV_KEYS=('CUDA_PATH','CUDA_VISIBLE_DEVICES','CUDA_MODULE_LOADING','CUDA_MODULE_DATA_LOADING','CUDA_BINARY_LOADER_THREAD_COUNT','CUDA_CACHE_PATH','CUDA_CACHE_MAXSIZE','CUDA_CACHE_DISABLE','CUDA_FORCE_PTX_JIT','CUDA_DISABLE_PTX_JIT','CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION','CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION','CUBLAS_WORKSPACE_CONFIG','CUBLASLT_HEURISTICS_CACHE_CAPACITY','DISABLE_ADDMM_CUDA_LT','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONHASHSEED')
PREFIXES=('torch_cuda','onnxruntime_providers_cuda','cudart','cublas','cudnn','nvrtc','nvjitlink','nvinfer','nvcuda','cupti')

def file_version(path):
 if os.name!='nt':return None
 api=C.WinDLL('version.dll');api.GetFileVersionInfoSizeW.argtypes=[C.c_wchar_p,C.c_void_p];api.GetFileVersionInfoW.argtypes=[C.c_wchar_p,C.c_uint32,C.c_uint32,C.c_void_p];api.VerQueryValueW.argtypes=[C.c_void_p,C.c_wchar_p,C.POINTER(C.c_void_p),C.POINTER(C.c_uint)]
 size=api.GetFileVersionInfoSizeW(str(path),None)
 if not size:return None
 data=C.create_string_buffer(size)
 if not api.GetFileVersionInfoW(str(path),0,size,data):return None
 value=C.c_void_p();length=C.c_uint()
 if not api.VerQueryValueW(data,'\\',C.byref(value),C.byref(length))or length.value<16:return None
 words=C.cast(value,C.POINTER(C.c_uint32));a,b=words[2],words[3];return[a>>16,a&65535,b>>16,b&65535]

def snapshot(torch,model=None,inputs=None):
 import psutil
 begin=time.perf_counter();initialized=torch.cuda.is_initialized()
 result=dict(environment={key:os.environ.get(key)for key in ENV_KEYS},cudaInitialized=initialized,packages={key:dict(file=getattr(sys.modules.get(key),'__file__',None),version=getattr(sys.modules.get(key),'__version__',None))for key in ['torch','transformers','onnxruntime','tensorrt']},libraries=[],inputs={key:dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device))for key,value in(inputs or{}).items()if hasattr(value,'shape')})
 result['policy']=dict(torchCompiledCuda=torch.version.cuda,float32MatmulPrecision=torch.get_float32_matmul_precision(),matmulTf32=torch.backends.cuda.matmul.allow_tf32,cudnnTf32=torch.backends.cudnn.allow_tf32,fp16ReducedPrecisionReduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,deterministic=torch.are_deterministic_algorithms_enabled(),flashSdp=torch.backends.cuda.flash_sdp_enabled(),memEfficientSdp=torch.backends.cuda.mem_efficient_sdp_enabled(),mathSdp=torch.backends.cuda.math_sdp_enabled(),cpuThreads=torch.get_num_threads())
 result['policy'].update(gradEnabled=torch.is_grad_enabled(),inferenceMode=torch.is_inference_mode_enabled(),cudaAutocast=torch.is_autocast_enabled('cuda'),cudaAutocastDtype=str(torch.get_autocast_dtype('cuda')),cudnnSdp=torch.backends.cuda.cudnn_sdp_enabled())
 if model is not None:result['model']=dict(className=type(model).__name__,dtype=str(next(model.parameters()).dtype),attentionImplementation=getattr(model.config,'_attn_implementation',None))
 if initialized and os.name=='nt':
  lib=C.WinDLL('nvcuda.dll');state={}
  for name,key in [('cuDriverGetVersion','driverApiVersion'),('cuModuleGetLoadingMode','kernelLoadingMode'),('cuCtxGetFlags','contextFlags'),('cuCtxGetDevice','deviceOrdinal')]:
   value=C.c_uint();function=getattr(lib,name);function.argtypes=[C.POINTER(C.c_uint)];code=function(C.byref(value));state[key]=dict(result=code,value=value.value)
  lib.cuCtxGetCurrent.argtypes=[C.POINTER(C.c_void_p)];context=C.c_void_p();code=lib.cuCtxGetCurrent(C.byref(context));state['context']=dict(result=code,handle=context.value)
  if context.value:
   lib.cuCtxGetApiVersion.argtypes=[C.c_void_p,C.POINTER(C.c_uint)];value=C.c_uint();code=lib.cuCtxGetApiVersion(context,C.byref(value));state['contextApiVersion']=dict(result=code,value=value.value)
   result['streamHandle']=torch.cuda.current_stream().cuda_stream
  result['driver']=state
 for mapping in psutil.Process().memory_maps():
  path=Path(mapping.path)
  if path.suffix.lower()!='.dll'or not path.name.lower().startswith(PREFIXES):continue
  try:stat=path.stat();result['libraries'].append(dict(path=str(path),bytes=stat.st_size,mtimeNs=stat.st_mtime_ns,fileVersion=file_version(path)))
  except OSError as error:result['libraries'].append(dict(path=str(path),error=str(error)))
 result['snapshotMs']=(time.perf_counter()-begin)*1000;return result
