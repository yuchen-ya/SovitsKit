"""Create a private inference-only Python copy from an observed local runtime.
Run with the source interpreter. Never modifies its packages; does not download.
This is a local reuse tool, not a redistributable runtime release builder.
"""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import sys
from packaging.requirements import Requirement

parser = argparse.ArgumentParser()
parser.add_argument("--imports", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--extend", action='store_true', help='Add missing dependency roots to an existing SovitsKit-owned copy without overwriting roots')
parser.add_argument("--extra", nargs='*', default=[], help='Additional already installed distributions needed for an optional backend')
args = parser.parse_args()
origin = Path(sys.prefix).resolve()
site = origin / "Lib" / "site-packages"
target = Path(args.out).resolve()
previous = None
if args.extend and target.is_dir():
    previous=json.loads((target/'sovitskit-runtime.json').read_text(encoding='utf8'))
    if previous.get('kind') != 'local-observed-inference-copy': raise RuntimeError('Not a SovitsKit-owned runtime')
if (target.exists() and not previous) or target == origin or origin in target.parents:
    raise RuntimeError("Destination must be a new directory outside the source environment")
observed = json.loads(Path(args.imports).read_text(encoding="utf-8-sig"))
roots = set(observed["roots"])
mapping = metadata.packages_distributions()
pending = [name for root in roots for name in mapping.get(root.removesuffix('.py'), [])]
pending += ["packaging", "psutil", "setuptools", "rich", "loguru"]  # optional upstream Graph logging imports
pending += args.extra
seen = set()
distributions = []
while pending:
    name = pending.pop()
    canonical = name.lower().replace('_', '-')
    if canonical in seen: continue
    seen.add(canonical)
    dist = metadata.distribution(name)
    distributions.append(dict(name=dist.metadata['Name'], version=dist.version, license=dist.metadata.get('License-Expression') or dist.metadata.get('License'), homepage=dist.metadata.get('Home-page')))
    for file in dist.files or []:
        if file.parts and file.parts[0] not in ('..', '.'):
            roots.add(file.parts[0])
    for dependency in dist.requires or []:
        req = Requirement(dependency)
        if req.marker is None or req.marker.evaluate({"extra": ""}): pending.append(req.name)

if previous:
    old_versions={p['name'].lower().replace('_','-'):p['version'] for p in previous['packages']}
    for dist in distributions:
        old=old_versions.get(dist['name'].lower().replace('_','-'))
        if old is not None and old != dist['version']:
            raise RuntimeError(f"Refusing to mix runtime package versions: {dist['name']}")

target.mkdir(parents=True, exist_ok=bool(previous))
ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '*.pdb', '*.lib', '*.h', '*.hpp')
for file in origin.iterdir():
    if file.is_file() and not (target/file.name).exists() and (file.suffix.lower() == '.dll' or file.name in ('python.exe','pythonw.exe','LICENSE_PYTHON.txt')):
        shutil.copy2(file, target / file.name)
for folder in ('DLLs', 'Lib'):
    if not (target/folder).exists(): shutil.copytree(origin / folder, target / folder, ignore=lambda p,n: set(ignore(p,n)) | ({'site-packages'} if Path(p) == origin / 'Lib' else set()))
outsite = target / 'Lib' / 'site-packages'
outsite.mkdir(exist_ok=bool(previous))
for root in sorted(roots):
    src = site / root
    if not src.exists(): continue
    if (outsite/root).exists(): continue
    if src.is_symlink(): raise RuntimeError(f"Refusing linked package root: {root}")
    if src.is_dir(): shutil.copytree(src, outsite / root, ignore=ignore)
    else:
        if src.suffix == '.pth' and (str(origin).lower() in src.read_text(encoding='utf8').lower()):
            raise RuntimeError(f"External source path in {root}")
        shutil.copy2(src, outsite / root)
# Copy only native libraries observed in the working inference process, plus stdlib SSL/compression dependencies.
native = [Path(p) for p in observed.get('native', [])]
for pattern in ('libcrypto*.dll','libssl*.dll','sqlite3.dll','liblzma*.dll','libbz2*.dll','ffi*.dll','zstd*.dll'):
    native.extend((origin / 'Library' / 'bin').glob(pattern))
for src in native:
    rel = src.resolve().relative_to(origin)
    if rel.parts[0].lower() == 'lib': continue  # already copied with its owning package
    dest = target / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists(): shutil.copy2(src, dest)
manifest = dict(kind='local-observed-inference-copy', sourcePython=sys.version, packages=sorted(distributions,key=lambda x:x['name'].lower()), roots=sorted(roots), notes='Runtime not published. Package licenses retained with copied metadata. Full redistribution audit remains required. Headers, development libs and bytecode caches excluded.')
(target / 'sovitskit-runtime.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
print(json.dumps(dict(destination=str(target), packages=len(distributions), roots=len(roots)),indent=2))
