"""MIT. Standard TensorRT cache contract; no TensorRT-RTX portability claim."""
import functools
import hashlib
import importlib.metadata
import inspect
import json
import platform
import struct
from pathlib import Path

class CacheCompatibilityError(RuntimeError):
    pass

def exporter_hash(exporter):
    source=exporter if isinstance(exporter,str) else inspect.getsource(exporter)
    return hashlib.sha256(source.strip().encode('utf8')).hexdigest()

def engine_contract(kind, exporter):
    variants={}
    for name in ['tensorrt','tensorrt_cu12','tensorrt_cu12_bindings','tensorrt_cu12_libs','tensorrt_cu13','tensorrt_cu13_bindings','tensorrt_cu13_libs']:
        try:variants[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    return dict(schemaVersion=2,engineFamily='TensorRT',os=platform.system(),architecture=platform.machine().lower(),pointerBits=struct.calcsize('P')*8,
        installedTensorRtPackages=variants,exporterSha256=exporter_hash(exporter),
        build=dict(networkFlags=['STRONGLY_TYPED'] if kind=='speaker' else [],builderFlags=[] if kind=='speaker' else ['FP16'],workspaceMiB=256 if kind=='speaker' else 512,
                   versionCompatible=False,hardwareCompatibility='NONE',otherSettings='recorded TensorRT defaults; not overridden'))

def validate_identity(manifest_path, manifest, expected):
    recorded=manifest.get('identity',{})
    if 'engineContract' not in recorded:
        sidecar=Path(str(manifest_path)+'.contract-v2.json')
        if not sidecar.is_file():
            raise CacheCompatibilityError('Legacy TensorRT cache lacks OS/build contract; rebuild locally in a new output directory or explicitly attest this local build with migrate-engine-contract.py; ordinary CUDA fallback is permitted')
        proof=json.loads(sidecar.read_text(encoding='utf8'))
        digest=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
        if proof.get('legacyManifestSha256')!=digest or not proof.get('localBuildAttested'):
            raise CacheCompatibilityError('TensorRT local-build migration proof is stale/unattested; rebuild locally')
        recorded={**recorded,'engineContract':proof.get('engineContract')}
    if not manifest.get('validated') or recorded!=expected:
        raise CacheCompatibilityError('TensorRT OS/architecture/GPU/version/model/export/build contract mismatch or unvalidated; rebuild locally; ordinary CUDA fallback is permitted')

def guarded_initialization(cls):
    original=cls.__init__
    @functools.wraps(original)
    def initialize(self,*args,**kwargs):
        try:original(self,*args,**kwargs)
        except (CacheCompatibilityError,ImportError):
            self.__dict__.clear()
            raise
        except (FileNotFoundError,json.JSONDecodeError) as error:
            self.__dict__.clear()
            raise CacheCompatibilityError('Missing/invalid TensorRT cache; rebuild locally') from error
        except Exception as error:
            self.__dict__.clear()
            # MemoryError bypasses the bridge's optional-TRT RuntimeError fallback.
            # The bridge reports failure and exits, releasing its entire CUDA context.
            raise MemoryError('TensorRT initialization failed; partial owned objects released. Close this Session, free resources and retry a new Session; no silent CPU switch: '+str(error)) from error
    cls.__init__=initialize
    return cls
