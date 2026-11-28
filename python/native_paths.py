"""MIT. Process-local native DLL roots for independent Python and Windows venv."""
import os
from pathlib import Path
import sys

def dll_directories(prefix=None,base_prefix=None):
    prefix=Path(prefix or sys.prefix);base=Path(base_prefix or sys.base_prefix)
    roots=[prefix]
    # A normal isolated venv must not silently borrow third-party DLLs from its
    # base environment. Explicit system-site-packages reuse may inherit them.
    cfg=prefix/'pyvenv.cfg'
    inherits=cfg.is_file() and any(line.strip().lower()=='include-system-site-packages = true' for line in cfg.read_text(encoding='utf8').splitlines())
    if prefix.resolve()==base.resolve() or inherits:roots.append(base)
    result=[];seen=set()
    for root in roots:
        for suffix in ['Library/bin','Lib/site-packages/torch/lib']:
            path=(root/suffix).resolve();key=os.path.normcase(str(path))
            if key not in seen and path.is_dir():result.append(path);seen.add(key)
    return result

def add_dll_directories():
    if os.name!='nt':return []
    # Keep returned handles alive for the entire owning child process.
    return [os.add_dll_directory(str(path)) for path in dll_directories()]
