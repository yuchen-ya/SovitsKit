// MIT. Real local-kit smoke. CPU/GPU acceptance, not a latency distribution.
import {readFile,writeFile,mkdir,unlink,access} from 'node:fs/promises';
import {createWriteStream} from 'node:fs';
import {spawn,execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {resolve,join,dirname} from 'node:path';
import {performance} from 'node:perf_hooks';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const [kitArg,requestFile,outArg,mode]=process.argv.slice(2),kit=resolve(kitArg),out=resolve(outArg);
if(!['cpu','cuda','trt'].includes(mode))throw Error('Specify cpu, cuda or trt');
if(mode!=='cpu'&&!process.argv.includes('--gpu'))throw Error('Coordinate GPU window explicitly with --gpu');
await mkdir(out);const exec=promisify(execFile),config=JSON.parse(await readFile(join(kit,'sovitskit.local.json'),'utf8'));
if(mode!=='trt'){config.device=mode;config.acceleration='none';delete config.trtGptDirectory;delete config.trtSovitsDirectory;delete config.trtSpeakerEngine;}
const local=join(kit,`smoke-${mode}-${Date.now()}.local.json`);await writeFile(local,JSON.stringify(config,null,2)+'\n',{flag:'wx'});
const python=dirname(resolve(kit,config.python)),node=join(kit,'node/node.exe'),runner=join(kit,'portable/kit.mjs');
const system=process.env.SystemRoot??process.env.WINDIR;
const env={...process.env,PATH:[join(kit,'node'),python,join(system,'System32'),system].join(';'),PYTHONPATH:'',PYTHONHOME:'',CONDA_PREFIX:'',PYTHONDONTWRITEBYTECODE:'1',PYTHONNOUSERSITE:'1',HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'};
const request=JSON.parse(await readFile(requestFile,'utf8')).request;
const payload={input:request.text,language:request.language,response_format:'pcm',seed:request.seed,top_k:request.topK,top_p:request.topP,temperature:request.temperature};
const report={mode,request,network:'Python socket connections denied with a temporary owned hook; child PATH restricted to local Node/Python and Windows; OS network policy unchanged',samples:[]};
const hook=join(python,'Lib/site-packages/sitecustomize.py'),audit=join(out,'socket-attempts.jsonl');
await writeFile(audit,'',{flag:'wx'});env.SOVITSKIT_OFFLINE_AUDIT_LOG=audit;
await writeFile(hook,`import os,socket\ndef _deny(*args,**kwargs):\n with open(os.environ['SOVITSKIT_OFFLINE_AUDIT_LOG'],'a') as f:f.write('blocked-network-attempt\\n')\n raise RuntimeError('Network disabled in private portable acceptance')\nsocket.socket.connect=_deny\nsocket.socket.connect_ex=_deny\nsocket.create_connection=_deny\n`,{flag:'wx'});
let child,closed=false,ready,stopSucceeded=false,startedAt;
const sha=b=>createHash('sha256').update(b).digest('hex');
async function post(path,value){return fetch(ready.url+path,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(value)});}
async function idle(){for(let i=0;i<100;i++){if(!(await(await fetch(ready.url+'/health')).json()).busy)return;await new Promise(r=>setTimeout(r,25));}throw Error('Service did not become idle');}
async function speech(id){
 const t=performance.now(),r=await post('/v1/audio/speech',{...payload,request_id:id});assert.equal(r.status,200);
 let first,bytes=0;const chunks=[];for await(const chunk of r.body){if(first===undefined){const observed=performance.now();first=observed-t;report.processStartToFirstPcmMs??=observed-startedAt;}chunks.push(Buffer.from(chunk));bytes+=chunk.length;}
 const pcm=Buffer.concat(chunks),sampleRate=Number(r.headers.get('x-tts-sample-rate'));assert.equal(pcm.length%2,0);assert.ok(sampleRate>0&&bytes>0);
 let peak=0,sum=0,clipped=0;for(let i=0;i<bytes;i+=2){const v=pcm.readInt16LE(i);peak=Math.max(peak,Math.abs(v));sum+=v*v;if(Math.abs(v)>=32767)clipped++;}
 return {pcm,metrics:{firstPcmMs:first,totalMs:performance.now()-t,pcmBytes:bytes,sampleRate,audioSeconds:bytes/2/sampleRate,pcmSha256:sha(pcm),rms:Math.sqrt(sum/(bytes/2)),peak,clipped}};
}
try{
 const t=performance.now();startedAt=t;const stdout=createWriteStream(join(out,'service.stdout.jsonl'),{flags:'wx'}),stderr=createWriteStream(join(out,'service.stderr.log'),{flags:'wx'});
 child=spawn(node,[runner,'start','--config',local,'--port','0'],{cwd:kit,env,windowsHide:true,stdio:['ignore','pipe','pipe']});report.nodePid=child.pid;
 child.once('exit',()=>closed=true);child.stderr.pipe(stderr);child.stdout.pipe(stdout);
 ready=await new Promise((resolve,reject)=>{
  let buffer='';const timer=setTimeout(()=>reject(Error('Portable service readiness timed out')),600000);
  child.once('error',e=>{clearTimeout(timer);reject(e);});child.once('exit',code=>{clearTimeout(timer);reject(Error('Portable service exited before ready: '+code));});
  child.stdout.on('data',chunk=>{buffer+=chunk.toString();let end;while((end=buffer.indexOf('\n'))>=0){const line=buffer.slice(0,end);buffer=buffer.slice(end+1);try{const v=JSON.parse(line);if(v.ready){clearTimeout(timer);resolve(v);}}catch{}}});
 });
 report.readyMs=performance.now()-t;report.runtime=ready.backend;
 assert.equal(resolve(ready.backend.executable),join(python,'python.exe'));assert.equal(resolve(ready.backend.prefix),python);
 report.health=await(await fetch(ready.url+'/health')).json();
 if(mode==='trt')assert.equal(report.health.backend.trtModules.length,5);else assert.equal(report.health.backend.trtModules.length,0);
 const first=await speech('portable-first');report.samples.push(first.metrics);report.readyPlusFirstRequestMs=report.readyMs+first.metrics.firstPcmMs;
 const warm=await speech('portable-warm');report.samples.push(warm.metrics);await writeFile(join(out,'sample.pcm'),warm.pcm,{flag:'wx'});
 const cancelled=await post('/v1/audio/speech',{...payload,request_id:'portable-cancel'});assert.equal(cancelled.status,200);
 const reader=cancelled.body.getReader();await reader.read();const cancelStart=performance.now(),ack=await(await post('/v1/audio/cancel',{request_id:'portable-cancel'})).json();
 assert.equal(ack.cancelled,true);report.cancelAckMs=performance.now()-cancelStart;await reader.cancel().catch(()=>{});await idle();
 const recovered=await speech('portable-recover');assert.equal(recovered.metrics.pcmSha256,warm.metrics.pcmSha256);report.recovery={...recovered.metrics,pcmMatches:true};
 const stopStart=performance.now();report.stop=(await exec(node,[runner,'stop'],{cwd:kit,env,windowsHide:true})).stdout.trim();stopSucceeded=true;
 for(let i=0;i<200&&!closed;i++)await new Promise(r=>setTimeout(r,25));assert.equal(closed,true);report.stopMs=performance.now()-stopStart;
 await assert.rejects(access(join(kit,'state/service.local.json')),{code:'ENOENT'});
 let workerAlive=true;try{process.kill(ready.backend.pid,0);}catch(e){if(e.code==='ESRCH')workerAlive=false;else throw e;}assert.equal(workerAlive,false);report.workerExited=true;
 assert.equal((await readFile(audit,'utf8')).trim(),'');report.pythonSocketAttempts=0;report.passed=true;
}finally{
 if(child&&!closed&&!stopSucceeded){try{await exec(node,[runner,'stop'],{cwd:kit,env,windowsHide:true});}catch(e){report.cleanupError=e.message;}}
 await unlink(hook);report.temporaryHookRemoved=true;await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
}
console.log(JSON.stringify({passed:report.passed,mode,readyMs:report.readyMs,samples:report.samples,workerExited:report.workerExited,cancelAckMs:report.cancelAckMs,stopMs:report.stopMs}));
