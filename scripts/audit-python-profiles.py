"""MIT. Official metadata-only audit; never installs or downloads package payloads."""
import argparse,concurrent.futures,datetime,email.parser,hashlib,html.parser,importlib.util,json,re,urllib.parse,urllib.request
from pathlib import Path
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename
from pip._vendor.packaging.markers import default_environment

def canon(s):return re.sub(r'[-_.]+','-',s).lower()
ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser();parser.add_argument('out');parser.add_argument('--metadata-cache');args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False);cache=Path(args.metadata_cache)if args.metadata_cache else None
spec=importlib.util.spec_from_file_location('environment_check',ROOT/'python/check_environment.py');check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
profiles={name:check.parse(ROOT/'requirements'/(name+'.txt')) for name in ['cpu','cuda128','trt-cu13']}
pins={canon(n):v for n,v in profiles['cpu'][1].items()};pins.update({'torch':'2.9.1','torchaudio':'2.9.1','onnxruntime':'1.23.2','onnxruntime-gpu':'1.23.2','onnx':'1.21.0','tensorrt':'10.16.1.11','tensorrt-cu13':'10.16.1.11','tensorrt-cu13-libs':'10.16.1.11','tensorrt-cu13-bindings':'10.16.1.11'})
tag_ranks={tag:i for i,tag in enumerate(sys_tags())};tags=set(tag_ranks);env={**default_environment(),'extra':''};records={};errors=[]
def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SovitsKit-profile-metadata-audit/0.1'}),timeout=25)as r:
        raw=r.read(8*1024*1024+1)
        if len(raw)>8*1024*1024:raise ValueError('Metadata exceeds bounded read')
        return raw
def metadata(item):
    name,version=item;url='https://pypi.org/pypi/'+urllib.parse.quote(name)+'/'+urllib.parse.quote(version)+'/json'
    try:
        cached=cache/(name+'.pypi.json')if cache else None
        raw=cached.read_bytes()if cached and cached.is_file()else fetch(url);data=json.loads(raw);info=data['info'];compatible=[];source=[]
        if str(info['version'])!=version:raise ValueError('Wrong cached metadata version')
        (out/(name+'.pypi.json')).write_bytes(raw)
        for file in data['urls']:
            entry=dict(filename=file['filename'],url=file['url'],bytes=file['size'],sha256=file['digests']['sha256'],kind=file['packagetype'])
            if file.get('yanked'):continue
            if file['packagetype']=='bdist_wheel':
                try:
                    if not(tags&parse_wheel_filename(file['filename'])[3]):continue
                except Exception:continue
                entry['compatibilityRank']=min(tag_ranks[t]for t in tags&parse_wheel_filename(file['filename'])[3])
                compatible.append(entry)
            elif file['packagetype']=='sdist':source.append(entry)
        return name,dict(version=version,source=url,metadataSha256=hashlib.sha256(raw).hexdigest(),python=info.get('requires_python'),pythonCompatible=not info.get('requires_python') or SpecifierSet(info['requires_python']).contains(env['python_full_version']),requiresDist=info.get('requires_dist'),licenseExpression=info.get('license_expression'),declaredLicense=(info.get('license')or'')[:250],wheels=sorted(compatible,key=lambda x:(x['compatibilityRank'],x['bytes'])),sdists=source)
    except Exception as e:return name,dict(error=str(e),source=url,version=version)
with concurrent.futures.ThreadPoolExecutor(max_workers=8)as pool:
    for i,(name,record)in enumerate(pool.map(metadata,pins.items()),1):
        records[name]=record
        if i%20==0:print(json.dumps(dict(metadataCompleted=i,total=len(pins))),flush=True)

class Links(html.parser.HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.links.append(dict(attrs))
torch_artifacts={}
old_torch=json.loads((cache/'audit.json').read_text()).get('torchArtifacts',{})if cache and(cache/'audit.json').is_file()else{}
for backend in ['cpu','cu128']:
 for name in ['torch','torchaudio']:
    url='https://download.pytorch.org/whl/'+backend+'/'+name+'/'
    try:
        if backend+'-'+name in old_torch and 'error'not in old_torch[backend+'-'+name] and tags&parse_wheel_filename(old_torch[backend+'-'+name]['filename'])[3] and str(parse_wheel_filename(old_torch[backend+'-'+name]['filename'])[1])=='2.9.1+'+backend:
            torch_artifacts[backend+'-'+name]=old_torch[backend+'-'+name];continue
        links=Links();links.feed(fetch(url).decode());chosen=[]
        for link in links.links:
            href=urllib.parse.urljoin(url,link.get('href',''));filename=urllib.parse.unquote(urllib.parse.urlparse(href).path.rsplit('/',1)[-1])
            try:n,v,build,wheel_tags=parse_wheel_filename(filename)
            except Exception:continue
            if str(v)!='2.9.1+'+backend or not tags&wheel_tags:continue
            part=urllib.parse.urlparse(href);checksum=urllib.parse.parse_qs(part.fragment).get('sha256',[None])[0];download=urllib.parse.urlunparse(part._replace(fragment=''))
            with urllib.request.urlopen(urllib.request.Request(download,method='HEAD'),timeout=25)as r:size=int(r.headers.get('Content-Length','0'))
            entry=dict(filename=filename,url=download,bytes=size,sha256=checksum,index=url,metadataAdvertised=link.get('data-dist-info-metadata')or link.get('data-core-metadata'))
            if entry['metadataAdvertised']:
                raw=fetch(download+'.metadata')
                expected=str(entry['metadataAdvertised']).removeprefix('sha256=')
                if re.fullmatch('[a-f0-9]{64}',expected)and hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('PEP658 metadata hash mismatch')
                (out/(backend+'-'+name+'.METADATA')).write_bytes(raw);meta=email.parser.BytesParser().parsebytes(raw);entry['requiresDist']=meta.get_all('Requires-Dist',[])
            chosen.append(entry)
        if len(chosen)!=1:raise ValueError('Expected one exact compatible wheel, found '+str(len(chosen)))
        torch_artifacts[backend+'-'+name]=chosen[0]
    except Exception as e:torch_artifacts[backend+'-'+name]={'error':str(e),'index':url}

audits={}
for profile,(roots,constraints)in profiles.items():
    choices={canon(n):v for n,v in constraints.items()};choices.update({canon(n):v for n,v in roots.items()if v});choices.update({n:pins[n]for n in ['torch','torchaudio','onnxruntime','onnxruntime-gpu','onnx','tensorrt','tensorrt-cu13','tensorrt-cu13-libs','tensorrt-cu13-bindings']if n not in choices})
    pending=[(canon(n),set())for n in roots];visited={};conflicts=[];missing=[];dynamic=[];artifacts={}
    while pending:
        name,extras=pending.pop()
        if name in visited and extras<=visited[name]:continue
        extras|=visited.get(name,set());visited[name]=extras;record=records.get(name)
        if not record:missing.append(dict(name=name,reason='No reference version pin'));continue
        if record.get('error'):missing.append(dict(name=name,reason=record['error']));continue
        if not record['pythonCompatible']:conflicts.append(dict(name=name,requiresPython=record['python']))
        wheel=record['wheels'][0]if record['wheels']else(record['sdists'][0]if record['sdists']else None)
        if name in ['torch','torchaudio']:
            candidate=torch_artifacts[('cpu'if profile=='cpu'else'cu128')+'-'+name]
            wheel=None if 'error'in candidate else{**candidate,'kind':'bdist_wheel'}
        if wheel:artifacts[name]=dict(name=name,version=choices.get(name),**wheel)
        else:missing.append(dict(name=name,reason='No compatible artifact; see metadata'))
        requirements=wheel.get('requiresDist')if wheel and 'requiresDist'in wheel else record['requiresDist']
        if requirements is None:
            if wheel and wheel['kind']=='sdist':dynamic.append(name)
            requirements=[]
        for text in requirements:
            req=Requirement(text)
            if req.marker and not any(req.marker.evaluate({**env,'extra':extra})for extra in {''}|extras):continue
            dep=canon(req.name);selected=choices.get(dep)
            if not selected:
                exact=[s.version for s in req.specifier if s.operator=='=='and'*'not in s.version]
                selected=exact[0]if len(exact)==1 else None
                if selected:choices[dep]=selected
            if not selected:missing.append(dict(name=dep,requiredBy=name,specifier=str(req.specifier),reason='Unpinned transitive dependency'));continue
            if req.specifier and not req.specifier.contains(selected):conflicts.append(dict(name=dep,selected=selected,requiredBy=name,specifier=str(req.specifier)))
            pending.append((dep,set(req.extras)))
    audits[profile]=dict(packages=len(visited),conflicts=conflicts,missing=missing,dynamicMetadataUnverified=sorted(set(dynamic)),extras={n:sorted(v)for n,v in visited.items()if v},artifactBytes=sum(a['bytes']for a in artifacts.values()),artifacts=sorted(artifacts.values(),key=lambda a:a['name']))
report=dict(checkedAt=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=env,scope='official metadata, compatibility tags and dependency specifiers; NOT an install or import proof',records=records,torchArtifacts=torch_artifacts,profiles=audits)
(out/'audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps({p:{k:v for k,v in a.items()if k!='artifacts'}for p,a in audits.items()},indent=2),flush=True)
