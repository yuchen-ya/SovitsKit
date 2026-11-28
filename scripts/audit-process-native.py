"""MIT. Loader-path audit of an owned worker; mapped-file names can alias hardlinks."""
import argparse,ctypes,json,os
from ctypes import wintypes
from pathlib import Path
import psutil
p=argparse.ArgumentParser();p.add_argument('pid',type=int);p.add_argument('prefix');args=p.parse_args()
prefix=Path(args.prefix).resolve();windows=Path(os.environ['SystemRoot']).resolve();process=psutil.Process(args.pid)
if Path(process.exe()).resolve()!=prefix/'python.exe':raise RuntimeError('Not the expected owned-prefix executable')
k=ctypes.WinDLL('kernel32',use_last_error=True);api=ctypes.WinDLL('psapi',use_last_error=True)
k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
k.CloseHandle.argtypes=[wintypes.HANDLE]
api.EnumProcessModulesEx.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.HMODULE),wintypes.DWORD,ctypes.POINTER(wintypes.DWORD),wintypes.DWORD]
api.GetModuleFileNameExW.argtypes=[wintypes.HANDLE,wintypes.HMODULE,wintypes.LPWSTR,wintypes.DWORD]
handle=k.OpenProcess(0x410,False,args.pid)
if not handle:raise ctypes.WinError(ctypes.get_last_error())
try:
 modules=(wintypes.HMODULE*4096)();needed=wintypes.DWORD()
 if not api.EnumProcessModulesEx(handle,modules,ctypes.sizeof(modules),ctypes.byref(needed),3):raise ctypes.WinError(ctypes.get_last_error())
 if needed.value>ctypes.sizeof(modules):raise RuntimeError('Module audit buffer insufficient')
 paths=[]
 for module in modules[:needed.value//ctypes.sizeof(wintypes.HMODULE)]:
  buffer=ctypes.create_unicode_buffer(32768)
  if not api.GetModuleFileNameExW(handle,module,buffer,len(buffer)):raise ctypes.WinError(ctypes.get_last_error())
  paths.append(buffer.value)
finally:k.CloseHandle(handle)
paths=sorted(set(paths));external=[x for x in paths if not Path(x).resolve().is_relative_to(prefix)and not Path(x).resolve().is_relative_to(windows)]
print(json.dumps(dict(pid=args.pid,executable=process.exe(),prefix=str(prefix),systemRoot=str(windows),method='EnumProcessModulesEx/GetModuleFileNameExW actual loader paths; memory_maps hardlink aliases are not loader origins',nativePaths=paths,unexpectedNativePaths=external,ok=not external),indent=2))
if external:raise RuntimeError('Loaded native dependency outside new prefix/Windows')
