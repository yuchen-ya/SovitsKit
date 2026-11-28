"""MIT. Offline metadata inventory, not an installer or a redistribution approval."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys

destination=Path(sys.argv[1]);destination.mkdir(parents=True,exist_ok=False)
prefix=Path(sys.prefix).resolve()
packages=[]
for dist in sorted(metadata.distributions(),key=lambda d:(d.metadata.get('Name') or '').lower()):
    name=dist.metadata.get('Name')
    if not name:continue
    files=[]
    for item in dist.files or []:
        path=Path(str(item))
        if '.dist-info' not in str(item) or not any(token in path.name.lower() for token in ['license','copying','notice']):continue
        actual=Path(dist.locate_file(item)).resolve()
        if not actual.is_relative_to(prefix) or not actual.is_file():continue
        data=actual.read_bytes();files.append(dict(path=actual.relative_to(prefix).as_posix(),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
    license_value=dist.metadata.get('License-Expression') or dist.metadata.get('License')
    if license_value and len(license_value)>200:license_value='See retained license files'
    packages.append(dict(name=name,version=dist.version,declaredLicense=license_value,licenseFiles=files))
external=[]
for path in sys.path:
    if path and not Path(path).resolve().is_relative_to(prefix):external.append(path)
report=dict(schemaVersion=1,python=platform.python_version(),implementation=platform.python_implementation(),machine=platform.machine(),
            runtimeIndependent=not external,externalImportPaths=external,packages=packages,
            status='observed-installed-metadata; wheel origins/hashes and redistribution review remain required')
(destination/'inventory.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
(destination/'requirements.observed.txt').write_text('# Observed versions only: NOT a hash-locked, verified wheelhouse.\n'+'\n'.join(f"{p['name']}=={p['version']}"for p in packages)+'\n',encoding='utf8')
print(json.dumps(dict(packages=len(packages),runtimeIndependent=not external,missingLicenseMetadata=sum(not p['declaredLicense'] and not p['licenseFiles']for p in packages))))
