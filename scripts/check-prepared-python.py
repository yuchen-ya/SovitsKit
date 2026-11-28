"""MIT. CPU/CUDA/TRT native isolation acceptance for a newly prepared interpreter."""
import argparse,ctypes,json,sys
from ctypes import wintypes
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('prefix');parser.add_argument('audio');parser.add_argument('--profile',choices=['cpu','cuda128','trt-cu13'],default='cpu');args=parser.parse_args();prefix=Path(args.prefix).resolve()
if Path(sys.prefix).resolve()!=prefix or Path(sys.base_prefix).resolve()!=prefix:raise RuntimeError('Acceptance requires a standalone fresh prefix, not inherited environment packages/DLLs')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from native_paths import add_dll_directories
from reference_audio import load_reference_audio
handles=add_dll_directories()
import torch,torchaudio,onnxruntime,numpy,transformers,x_transformers
audio,sr=load_reference_audio(args.audio)
assert (torch.version.cuda is None if args.profile=='cpu' else torch.version.cuda=='12.8') and not torch.cuda.is_initialized()
trt=None
if args.profile=='trt-cu13':
 import tensorrt
 trt=tensorrt.__version__
assert torch.isfinite(audio).all()
external=[]
for name,module in tuple(sys.modules.items()):
 file=getattr(module,'__file__',None)
 if file and 'site-packages'in str(file).lower()and not Path(file).resolve().is_relative_to(prefix):external.append(dict(name=name,path=str(file)))
if external:raise RuntimeError('External site packages: '+str(external))
psapi=ctypes.WinDLL('psapi');kernel=ctypes.WinDLL('kernel32');modules=(wintypes.HMODULE*4096)();needed=wintypes.DWORD()
kernel.GetCurrentProcess.restype=wintypes.HANDLE
psapi.EnumProcessModulesEx.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.HMODULE),wintypes.DWORD,ctypes.POINTER(wintypes.DWORD),wintypes.DWORD]
if not psapi.EnumProcessModulesEx(kernel.GetCurrentProcess(),modules,ctypes.sizeof(modules),ctypes.byref(needed),3):raise ctypes.WinError()
kernel.GetModuleFileNameW.argtypes=[wintypes.HMODULE,wintypes.LPWSTR,wintypes.DWORD]
native=[]
for module in modules[:needed.value//ctypes.sizeof(wintypes.HMODULE)]:
 buffer=ctypes.create_unicode_buffer(8192)
 if kernel.GetModuleFileNameW(module,buffer,len(buffer)):
  path=Path(buffer.value)
  if path.name.lower().startswith(('avcodec','avformat','avutil','swresample','swscale','libtorchcodec','c10','torch_cpu')):
   if not path.resolve().is_relative_to(prefix):raise RuntimeError('Borrowed native dependency: '+str(path))
   native.append(str(path.relative_to(prefix)))
print(json.dumps(dict(passed=True,prefix=str(prefix),profile=args.profile,tensorrt=trt,python=sys.version,torch=torch.__version__,torchaudio=torchaudio.__version__,torchCudaVersion=torch.version.cuda,cudaContextInitialized=torch.cuda.is_initialized(),ort=onnxruntime.__version__,providers=onnxruntime.get_available_providers(),externalSitePackages=external,native=native,decodedAudio=dict(sampleRate=sr,channels=audio.shape[0],samples=audio.shape[-1],seconds=audio.shape[-1]/sr))))
