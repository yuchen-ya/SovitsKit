// MIT. Isolated import and real CPU speech smoke for an explicitly staged runtime.
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {mkdir,readFile,writeFile,unlink} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {Session,loadConfig} from '../dist/index.js';
const [stageArg,configFile,requestFile,outArg]=process.argv.slice(2),stage=resolve(stageArg),out=resolve(outArg);
await mkdir(out);const python=join(stage,'python','python.exe');
const system=process.env.SystemRoot??process.env.WINDIR;
if(!system)throw Error('Windows system root is required');
const env={...process.env,PATH:[join(stage,'python'),join(system,'System32'),system].join(';'),PYTHONPATH:'',PYTHONHOME:'',PYTHONDONTWRITEBYTECODE:'1',PYTHONNOUSERSITE:'1',CUDA_VISIBLE_DEVICES:'',HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'};
const code=`
import sys,json,socket
from pathlib import Path
prefix=Path(sys.prefix).resolve();attempts=[]
def denied(*args,**kwargs):
 attempts.append('socket connection');raise RuntimeError('Network disabled in relocation test')
socket.socket.connect=denied;socket.socket.connect_ex=denied;socket.create_connection=denied
import torch,torchaudio,transformers,onnxruntime,tensorrt,numpy,soundfile
modules=[torch,torchaudio,transformers,onnxruntime,tensorrt,numpy,soundfile]
for module in modules:assert Path(module.__file__).resolve().is_relative_to(prefix),module.__name__
for entry in sys.path:
 if entry:assert Path(entry).resolve().is_relative_to(prefix),entry
assert not torch.cuda.is_initialized();assert not attempts
print(json.dumps(dict(python=sys.version,executable=sys.executable,prefix=str(prefix),modulePaths={m.__name__:str(Path(m.__file__).resolve().relative_to(prefix))for m in modules},cudaContextInitialized=False,pythonSocketAttempts=len(attempts))))
`;
const hook=join(stage,'python','Lib','site-packages','sitecustomize.py'),audit=join(out,'socket-attempts.jsonl');
await writeFile(audit,'',{flag:'wx'});env.SOVITSKIT_OFFLINE_AUDIT_LOG=audit;
await writeFile(hook,`# Temporary owned offline acceptance hook; removed by the runner.
import os,socket,json
def _deny(*args,**kwargs):
 with open(os.environ['SOVITSKIT_OFFLINE_AUDIT_LOG'],'a',encoding='utf8')as file:file.write(json.dumps(dict(event='blocked-network-attempt'))+'\\n')
 raise RuntimeError('Network disabled in relocated runtime acceptance')
socket.socket.connect=_deny
socket.socket.connect_ex=_deny
socket.create_connection=_deny
`,{flag:'wx'});
let session;const report={networkPolicy:'Python socket connections blocked during imports and CPU synthesis; sanitized PATH; no OS firewall rule changed',speech:[]};
try {
 const imported=JSON.parse((await promisify(execFile)(python,['-I','-B','-c',code],{env,windowsHide:true,maxBuffer:1024*1024})).stdout);report.imported=imported;
 // This process is a dedicated runner; the parent/global environment is untouched.
 Object.assign(process.env,env);
 const config=await loadConfig(configFile);if(config.device!=='cpu')throw Error('Relocation smoke must use CPU');config.python=python;
 const request=JSON.parse(await readFile(requestFile,'utf8')).request;
 session=await Session.start(config);report.runtime=session.runtimeInfo;
 if(resolve(String(session.runtimeInfo.prefix))!==resolve(stage,'python'))throw Error('Runtime prefix escaped staged copy');
 for(let i=0;i<2;i++)report.speech.push(await session.synthesize(request,join(out,`speech-${i}.wav`)));
 if((await readFile(audit,'utf8')).trim())throw Error('Unexpected Python network attempt in offline acceptance');report.socketAttempts=0;
}finally{if(session)await session.close();report.closed=true;await unlink(hook);report.temporaryHookRemoved=true;await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});}
console.log(JSON.stringify({importsIsolated:true,speechRequests:report.speech.length,audioSeconds:report.speech.map(m=>m.audioSeconds),closed:report.closed}));
