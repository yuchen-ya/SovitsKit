#!/usr/bin/env node
// MIT. A small local-import/foreground-service supervisor, not an installer.
import {mkdir,readFile,writeFile,unlink,lstat} from 'node:fs/promises';
import {resolve,dirname,relative,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createServer,createConnection} from 'node:net';
import {randomBytes,createHash} from 'node:crypto';
import {Session,loadConfig,doctor,createLocalServer} from '../dist/index.js';
import {copy,files,json,readJson,verify,inside,hash} from './files.mjs';

const root=resolve(dirname(fileURLToPath(import.meta.url)),'..'),record=join(root,'state','service.local.json');
const args=process.argv.slice(2),command=args.shift();
const flags=new Map();for(let i=0;i<args.length;i++){if(!args[i].startsWith('--')||!args[i+1]||args[i+1].startsWith('--'))throw Error('Expected --option value');flags.set(args[i],args[++i]);}
const configPath=resolve(root,flags.get('--config')??'sovitskit.local.json');
inside(root,configPath);
for(const key of flags.keys())if(!['--config','--from','--python','--node','--inventory','--port'].includes(key))throw Error('Unknown option: '+key);
const exists=async path=>lstat(path).then(()=>true,e=>{if(e.code==='ENOENT')return false;throw e;});
const rel=path=>relative(root,path).replaceAll('\\','/');
function confinedPython(path){const parent=dirname(root);inside(parent,path);if(!relative(parent,path).startsWith('python'+(process.platform==='win32'?'\\':'/')))throw Error('Attach an existing sibling python/ tree inside this portable unit');return path;}

async function prepare(){
  for(const path of [join(root,'state'),configPath,join(root,'local-files.sha256.json'),join(root,'local-components.json'),join(root,'node')])if(await exists(path))throw Error('Refusing to overwrite local state: '+path);
  const from=flags.get('--from');if(!from)throw Error('prepare requires --from an existing authorized local configuration');
  const original=await loadConfig(resolve(from));
  const python=confinedPython(resolve(root,flags.get('--python')??'../python/python.exe'));
  if(!await exists(python))throw Error('Missing imported Python; no download or installation is performed');
  const runtimeManifest=resolve(dirname(python),'..','runtime-files.sha256.json');
  if(!await exists(runtimeManifest))throw Error('Attach a previously staged runtime with runtime-files.sha256.json');
  // Validate in place. Never duplicate the large interpreter tree.
  console.log(JSON.stringify({runtime:await verify(dirname(python),await readJson(runtimeManifest),{exact:true})}));
  if((await lstat(original.source)).isSymbolicLink())throw Error('Linked runtime source is not supported');
  await mkdir(join(root,'state'));const entries=[];
  const source=join(root,'state/runtimes/gpt-sovits/source');
  const allowed=name=>{
    const parts=name.split('/');if(parts.some(p=>p.startsWith('.')||p==='__pycache__'||p==='node_modules'))return false;
    if(!['config.py','LICENSE','GPT_SoVITS','tools'].includes(parts[0]))return false;
    if(parts[0]==='GPT_SoVITS'&&parts[1]==='pretrained_models')return parts.length===2||(parts.length===3&&['sv','fast_langdetect'].includes(parts[2]))||name==='GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt'||name==='GPT_SoVITS/pretrained_models/fast_langdetect/lid.176.bin';
    return !/\.(?:pyc|log|wav|pcm|mp3|flac|ogg|bat|ps1)$/i.test(name);
  };
  for(const name of await files(original.source,allowed))await copy(join(original.source,name),join(source,name),'upstream-local-import',entries,root);
  const models={};
  for(const key of ['gpt','sovits','bert','hubert']){
    const source=original.models[key],stat=await lstat(source);if(stat.isSymbolicLink())throw Error('Linked model import is not supported');
    if(stat.isDirectory()) {
      models[key]='state/models/'+key;
      for(const name of await files(source,n=>!n.split('/').some(p=>p.startsWith('.')||p==='__pycache__')&&!/\.(?:log|pyc|wav|mp3|pcm)$/i.test(n)))await copy(join(source,name),join(root,models[key],name),'model-'+key+'-local-import',entries,root);
    } else {models[key]='state/models/'+key+(key==='gpt'?'.ckpt':'.pth');await copy(source,join(root,models[key]),'model-'+key+'-local-import',entries,root);}
  }
  const audio='state/models/reference'+(original.reference.audio.toLowerCase().endsWith('.wav')?'.wav':'.audio');
  await copy(original.reference.audio,join(root,audio),'reference-private-local-import',entries,root);
  const config={schemaVersion:1,backend:'python',device:original.device,acceleration:original.acceleration??'none',python:rel(python),source:rel(source),stateDir:'state',models,reference:{...original.reference,audio},threads:original.threads,timeoutMs:original.timeoutMs};
  for(const key of ['cacheSpeaker','retainCudaCache','trtCudaGraph','g2pwDevice','bertDevice','bertCpuDtype'])if(original[key]!==undefined)config[key]=original[key];
  for(const key of ['trtGptDirectory','trtSovitsDirectory','trtSpeakerEngine'])if(original[key]){
    const dest=join(root,'state/engines',key),stat=await lstat(original[key]);
    if(stat.isSymbolicLink())throw Error('Linked engine import is not supported');
    if(stat.isDirectory())for(const name of await files(original[key],(n,isDir)=>!n.split('/').some(p=>p.startsWith('.'))&&(isDir||/\.(?:plan|json)$/.test(n))))await copy(join(original[key],name),join(dest,name),'private-device-bound-engine',entries,root);
    else {await copy(original[key],dest,'private-device-bound-engine',entries,root);for(const suffix of ['.json','.compatibility.json'])if(await exists(original[key]+suffix))await copy(original[key]+suffix,dest+suffix,'private-device-bound-engine',entries,root);}
    config[key]=rel(dest);
  }
  // Reference caches and driver JIT caches are intentionally rebuilt in the new unit.
  if(flags.get('--node'))await copy(resolve(flags.get('--node')),join(root,'node/node.exe'),'node-private-local-import',entries,root);
  await json(configPath,config);
  entries.push({path:rel(configPath),bytes:(await lstat(configPath)).size,sha256:await hash(configPath),component:'private-relative-config'});
  const observed=await readJson(join(dirname(python),'sovitskit-runtime.json'));
  const inventory=flags.get('--inventory')?await readJson(resolve(flags.get('--inventory'))):undefined;
  const packages=(inventory?.packages??observed.packages).map(p=>({name:p.name,version:p.version,declaredLicense:p.declaredLicense??p.license??null,licenseFiles:p.licenseFiles??[],originalArtifactUrl:null,originalArtifactSha256:null,redistributionApproved:false}));
  // The audit is metadata only; validate retained notice hashes against this exact imported tree.
  for(const p of packages)for(const file of p.licenseFiles)if(await hash(inside(dirname(python),file.path))!==file.sha256)throw Error('Runtime license audit is stale: '+p.name);
  const bom={schemaVersion:1,status:'private-local-import; redistribution NOT approved',python:{version:inventory?.python??'observed installed copy',files:'../runtime-files.sha256.json',originalArtifactUrl:null,originalArtifactSha256:null},packages,
    node:{version:process.version,imported:!!flags.get('--node'),redistributionApproved:false,reason:'Executable origin and complete notices not verified by local import'},
    assets:[{component:'runtime source',expectedRevision:'e91506f1fba265e1841617c3042a1573206a7351',license:'MIT code; embedded data and native files separate',source:'https://github.com/RVC-Boss/GPT-SoVITS'},
      {component:'G2PW and dictionaries / ERes2NetV2',terms:'Apache projects; exact installed asset provenance not established',redistributionApproved:false},
      {component:'fastText lid.176.bin',terms:'CC BY-SA-3.0',source:'https://fasttext.cc/docs/en/language-identification.html',redistributionApproved:false},
      {component:'GPT/SoVITS / BERT / HuBERT / reference audio',terms:'Per-model and recording terms; explicit user import only',redistributionApproved:false},
      {component:'NVIDIA CUDA / cuDNN / TensorRT',terms:'NVIDIA agreements and version-specific redistributable lists; not MIT or Apache',redistributionApproved:false}],
    unknowns:['Original CPython/wheel/native binary URLs and archive hashes','Missing or incomplete installed dependency notices','Exact model, dictionary and recording revision/terms'],fileManifest:'local-files.sha256.json'};
  await json(join(root,'local-components.json'),bom);
  entries.push({path:'local-components.json',bytes:(await lstat(join(root,'local-components.json'))).size,sha256:await hash(join(root,'local-components.json')),component:'private-component-inventory'});
  await json(join(root,'local-files.sha256.json'),{schemaVersion:1,status:'private-local-import; NOT redistribution approval',pythonManifest:'../runtime-files.sha256.json',files:entries,bytes:entries.reduce((a,f)=>a+f.bytes,0)});
  console.log(JSON.stringify({prepared:true,config:rel(configPath),files:entries.length,redistributionApproved:false}));
}
async function stop(){
  const saved=await readJson(record);
  await new Promise((resolve,reject)=>{
    const socket=createConnection(saved.pipe);let result='';socket.setTimeout(30000,()=>socket.destroy(Error('Graceful stop timed out; no process was killed')));
    socket.once('connect',()=>socket.write(JSON.stringify({token:saved.token,command:'stop'})+'\n'));
    socket.on('data',chunk=>result+=chunk);socket.once('error',reject);socket.once('end',()=>result.trim()==='stopped'?resolve():reject(Error('Stop was not acknowledged')));
  });console.log('Owned service and model runtime stopped');
}
async function run(){
  await mkdir(dirname(record),{recursive:true});
  const token=randomBytes(32).toString('hex'),pipe='\\\\.\\pipe\\sovitskit-'+createHash('sha256').update(root.toLowerCase()).digest('hex').slice(0,24);
  // Exclusive ownership record is created before model loading. Never kill a PID from a stale file.
  await writeFile(record,JSON.stringify({pid:process.pid,pipe,token,state:'starting'})+'\n',{flag:'wx',mode:0o600});
  let session,service,control,stopping=false,resolveStopped,rejectStopped;
  const stopped=new Promise((a,b)=>{resolveStopped=a;rejectStopped=b;});
  const close=async()=>{if(stopping)return stopped;stopping=true;try{try{await service?.close();}finally{await session?.close();}resolveStopped();}catch(e){rejectStopped(e);}return stopped;};
  const signal=()=>{void close().catch(e=>console.error(e.message));};process.once('SIGINT',signal);process.once('SIGTERM',signal);
  try {
    const config=await loadConfig(configPath);session=await Session.start(config);
    if(stopping){await session.close();return;}
    service=await createLocalServer(session,{host:'127.0.0.1',port:Number(flags.get('--port')??9879)});
    control=createServer(socket=>{let input='';socket.setTimeout(5000,()=>socket.destroy());socket.on('data',chunk=>{input+=chunk;if(input.length>1024){socket.destroy();return;}if(!input.includes('\n'))return;socket.removeAllListeners('data');try{const v=JSON.parse(input);if(v.token!==token||v.command!=='stop'){socket.destroy();return;}socket.setTimeout(0);void close().then(()=>socket.end('stopped\n'),()=>socket.destroy());}catch{socket.destroy();}});});
    await new Promise((a,b)=>{control.once('error',b);control.listen(pipe,a);});
    console.log(JSON.stringify({ready:true,url:service.url,pid:process.pid,backend:session.runtimeInfo}));await stopped;
  } finally {
    process.off('SIGINT',signal);process.off('SIGTERM',signal);
    let failure;
    try{await service?.close();}catch(e){failure=e;}
    try{await session?.close();}catch(e){failure??=e;}
    control?.close();
    if(failure)throw failure; // Preserve the ownership record if cleanup is uncertain.
    const current=await readJson(record);if(current.token===token)await unlink(record);
  }
}
async function main(){
  if(!process.versions.node||Number(process.versions.node.split('.')[0])<22)throw Error('Node.js 22 or newer is required');
  if(command==='prepare')return prepare();
  if(command==='start')return run();
  if(command==='stop')return stop();
  if(command==='verify'){
    const core=await verify(root,await readJson(join(root,'core-files.sha256.json')));
    const local=await verify(root,await readJson(join(root,'local-files.sha256.json')));
    const c=await loadConfig(configPath),python=await verify(dirname(c.python),await readJson(resolve(dirname(c.python),'../runtime-files.sha256.json')),{exact:true});
    console.log(JSON.stringify({core,local,python,redistributionApproved:false}));return;
  }
  if(command==='doctor'){
    const c=await loadConfig(configPath),checks=await doctor(c);
    console.log(JSON.stringify({platform:process.platform,architecture:process.arch,node:process.version,device:c.device,acceleration:c.acceleration,checks,notes:['No model loaded; engine compatibility is checked by the worker on start.','New driver JIT compilation and first-reference costs are not hidden.','Local imports are not approved for redistribution.']},null,2));if(checks.some(c=>!c.exists))process.exitCode=1;return;
  }
  console.log('SovitsKit local portable kit\nprepare --from CONFIG [--python ../python/python.exe] [--node NODE_EXE]\nstart [--config FILE] [--port 9879]\nstop\ndoctor [--config FILE]\nverify\nNo downloads, dependency installation or model distribution.');
}
main().catch(error=>{console.error('SovitsKit portable: '+error.message);process.exitCode=1;});
