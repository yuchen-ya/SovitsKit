// MIT. Real single-Session interface/cancel acceptance; not a performance distribution.
import {readFile,writeFile,mkdir,readdir} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {createHash} from 'node:crypto';
import {performance} from 'node:perf_hooks';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [configFile,requestFile,output]=process.argv.slice(2),out=resolve(output);
const packageIndex=process.argv.indexOf('--package-root');
const sdkEntry=packageIndex>=0?pathToFileURL(resolve(process.argv[packageIndex+1],'dist/index.js')).href:new URL('../dist/index.js',import.meta.url).href;
const {Session,loadConfig,createLocalServer}=await import(sdkEntry);
await mkdir(out);const config=await loadConfig(configFile),request=JSON.parse(await readFile(requestFile,'utf8')).request;
if(config.device==='cuda' && !process.argv.includes('--gpu')) throw Error('GPU window must be coordinated; pass --gpu explicitly');
const sha=b=>createHash('sha256').update(b).digest('hex'),report={device:config.device,request,sdkEntry,timingBoundary:'Session.start measured separately; request clocks end on real PCM; existing disk/JIT caches and engines are retained; first and warm requests separate; not a process-wall or P50/P95 benchmark',cases:[]};
let session,service;
async function collect(stream) {const chunks=[];for await(const c of stream){assert.equal(c.format,'s16le');assert.equal(c.channels,1);assert.equal(c.requestId,stream.requestId);chunks.push(c.pcm);}return{metrics:await stream.completed,pcm:Buffer.concat(chunks)};}
async function post(path,body){return fetch(service.url+path,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});}
async function idle(){for(let i=0;i<100;i++){if(!(await(await fetch(service.url+'/health')).json()).busy)return;await new Promise(r=>setTimeout(r,25));}throw Error('Server did not become idle');}
try {
  const start=performance.now();session=await Session.start(config);report.startupMs=performance.now()-start;report.pid=session.runtimeInfo.pid;report.runtime=session.runtimeInfo;
  if(config.acceleration==='trt-gpt-sovits')assert.equal(report.runtime.trtModules.length,5);else if(config.acceleration==='none'||!config.acceleration)assert.equal(report.runtime.trtModules.length,0);
  report.first=await session.synthesize(request,join(out,'first.wav'));
  report.baseline=await session.synthesize(request,join(out,'baseline.wav'));const expected=(await readFile(join(out,'baseline.wav'))).subarray(44),expectedHash=sha(expected);report.expectedPcmSha256=expectedHash;
  if(config.acceleration==='trt-gpt-sovits'){assert.equal(report.baseline.accelerationUsed,'trt-gpt-sovits');assert.equal(report.baseline.fallbackReason,null);assert.equal(report.baseline.profile.trtGptFallbackCalls,0);assert.equal(report.baseline.profile.trtSovitsFallbackCalls,0);}
  const normal=await collect(session.synthesizeStream(request));assert.equal(sha(normal.pcm),expectedHash);report.cases.push({name:'iterator-full',metrics:normal.metrics,pcmMatches:true});
  const controller=new AbortController(),interrupted=session.synthesizeStream(request,{signal:controller.signal});await interrupted.next();const t=performance.now();controller.abort();await assert.rejects(interrupted.completed,{name:'AbortError'});report.cases.push({name:'signal-cancel-after-first-pcm',ackMs:performance.now()-t});
  const recovery=await collect(session.synthesizeStream(request));assert.equal(sha(recovery.pcm),expectedHash);report.cases.push({name:'signal-recovery',metrics:recovery.metrics,pcmMatches:true});
  const broken=session.synthesizeStream(request);const b=performance.now();for await(const c of broken)break;await assert.rejects(broken.completed,{name:'AbortError'});report.cases.push({name:'iterator-break',wallMs:performance.now()-b});
  service=await createLocalServer(session,{port:0});report.url=service.url;report.health=await(await fetch(service.url+'/health')).json();
  const payload={input:request.text,language:request.language,response_format:'pcm',seed:request.seed,top_k:request.topK,top_p:request.topP,temperature:request.temperature};
  const httpStart=performance.now(),response=await post('/v1/audio/speech',payload);assert.equal(response.status,200);const reader=response.body.getReader(),parts=[];let first;
  for(;;){const v=await reader.read();if(v.done)break;if(first===undefined)first=performance.now()-httpStart;parts.push(Buffer.from(v.value));}
  assert.equal(sha(Buffer.concat(parts)),expectedHash);report.cases.push({name:'http-full',requestToFirstPcmMs:first,totalMs:performance.now()-httpStart,pcmMatches:true});
  const pending=await post('/v1/audio/speech',{...payload,request_id:'cancel-me'}),r=pending.body.getReader();await r.read();
  assert.equal((await post('/v1/audio/speech',payload)).status,409);const ct=performance.now(),cancelled=await(await post('/v1/audio/cancel',{request_id:'cancel-me'})).json();assert.equal(cancelled.cancelled,true);await r.read().catch(()=>{});await idle();report.cases.push({name:'http-request-id-cancel',ackMs:performance.now()-ct});
  const disconnected=await post('/v1/audio/speech',{...payload,request_id:'disconnect-me'}),dr=disconnected.body.getReader();await dr.read();const dt=performance.now();await dr.cancel();await idle();report.cases.push({name:'http-disconnect',idleMs:performance.now()-dt});
  const final=await post('/v1/audio/speech',payload);assert.equal(final.status,200);assert.equal(sha(Buffer.from(await final.arrayBuffer())),expectedHash);report.cases.push({name:'http-recovery',pcmMatches:true});
  report.finalHealth=await(await fetch(service.url+'/health')).json();
  if(config.acceleration==='trt-gpt-sovits'){for(const m of [report.first,report.baseline,...report.cases.filter(c=>c.metrics).map(c=>c.metrics)]){assert.equal(m.accelerationUsed,'trt-gpt-sovits');assert.equal(m.fallbackReason,null);assert.equal(m.profile.trtGptFallbackCalls,0);assert.equal(m.profile.trtSovitsFallbackCalls,0);}assert.equal(report.finalHealth.backend.lastAccelerationUsed,'trt-gpt-sovits');assert.equal(report.finalHealth.backend.lastFallbackReason,null);}
  if(process.argv.includes('--native-audit')){report.nativeAudit=JSON.parse(execFileSync(config.python,['-I','-B',fileURLToPath(new URL('./audit-process-native.py',import.meta.url)),String(report.pid),session.runtimeInfo.prefix],{encoding:'utf8',windowsHide:true,maxBuffer:4*1024*1024}));assert.equal(report.nativeAudit.ok,true);}
  assert.equal(session.runtimeInfo.pid,report.pid);assert.equal((await readdir(out)).some(f=>f.endsWith('.part')),false);report.sameWorker=true;
} finally {if(service)await service.close();if(session)await session.close();report.closed=true;await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});}
console.log(JSON.stringify(report,null,2));
