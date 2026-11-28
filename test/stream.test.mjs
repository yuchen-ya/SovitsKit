// MIT. Protocol/HTTP tests with synthetic PCM, not neural inference benchmarks.
import test from 'node:test';
import {request as httpRequest} from 'node:http';
import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {Session,createLocalServer} from '../dist/index.js';

function fixture(run) {
  const child=new EventEmitter();child.stdin=new PassThrough();child.stdout=new PassThrough();child.stderr=new PassThrough();
  let ended=false;child.kill=()=>{if(!ended){ended=true;child.stdout.end();child.stderr.end();queueMicrotask(()=>child.emit('close',0,null));}return true;};
  child.stdin.once('finish',()=>child.kill());
  child.stdin.on('data',line=>{const command=JSON.parse(line);const send=e=>child.stdout.write(JSON.stringify({id:command.id??command.cancel,...e})+'\n');setImmediate(()=>run({command,send,child}));});
  const session=new Session({source:process.cwd(),stateDir:process.cwd(),threads:1,timeoutMs:1000,device:'cpu'},child);
  session.runtimeInfo={device:'cpu',trtModules:[],torchModules:['mock-for-test'],executable:'PRIVATE-PATH'};
  return session;
}
const pcm=(send,data='AQACAAMA')=>send({event:'pcm',sampleRate:32000,data});
const normal=({command,send})=>{if(command.cancel)send({event:'cancelled'});else{pcm(send);pcm(send);send({event:'done'});}};

test('public iterator owns PCM buffers and reports format/id/metrics',async()=>{
  const s=fixture(normal);
  try {
    const stream=s.synthesizeStream({text:'hello'}),chunks=[];
    for await(const chunk of stream) chunks.push(chunk);
    const m=await stream.completed;
    assert.equal(chunks.length,2);assert.equal(chunks[0].format,'s16le');assert.equal(chunks[0].channels,1);
    assert.equal(chunks[0].requestId,stream.requestId);assert.equal(chunks[0].sampleRate,32000);assert.equal(m.pcmBytes,12);
    chunks[0].pcm.fill(0);assert.equal(chunks[1].pcm.toString('base64'),'AQACAAMA');
    const next=s.synthesizeStream({text:'next'});for await(const c of next)assert.equal(c.requestId,2);
  } finally {await s.close();}
});

test('iterator break cancels paused producer and next request stays intact',async()=>{
  let count=0,cancels=0;
  const s=fixture(({command,send})=>{if(command.cancel){cancels++;send({event:'cancelled'});return;}count++;for(let i=0;i<8;i++)pcm(send,count===1?'AAA=':'AQACAAMA');if(count>1)send({event:'done'});});
  try {
    const first=s.synthesizeStream({text:'interrupt'});
    for await(const chunk of first) {assert.equal(chunk.pcm.length,2);break;}
    await assert.rejects(first.completed,{name:'AbortError'});assert.equal(cancels,1);
    let bytes=0;const second=s.synthesizeStream({text:'full'});for await(const c of second)bytes+=c.pcm.length;
    assert.equal(bytes,48);assert.equal((await second.completed).chunks,8);
  } finally {await s.close();}
});

test('AbortSignal cancels request while consumer is paused; pre-abort dispatches nothing',async()=>{
  let requests=0;
  const s=fixture(({command,send})=>{if(command.cancel){send({event:'cancelled'});return;}requests++;for(let i=0;i<6;i++)pcm(send);if(requests>1)send({event:'done'});});
  try {
    const before=AbortSignal.abort();assert.throws(()=>s.synthesizeStream({text:'x'},{signal:before}),{name:'AbortError'});assert.equal(requests,0);
    const controller=new AbortController(),first=s.synthesizeStream({text:'x'},{signal:controller.signal});
    await first.next();controller.abort();await assert.rejects(first.completed,{name:'AbortError'});await assert.rejects(first.next(),{name:'AbortError'});
    const second=s.synthesizeStream({text:'recover'});let n=0;for await(const c of second)n+=c.pcm.length;assert.equal(n,36);
  } finally {await s.close();}
});

test('Session close unblocks a backpressured stream',async()=>{
  const s=fixture(({send})=>{for(let i=0;i<8;i++)pcm(send);});
  const stream=s.synthesizeStream({text:'x'});await stream.next();await s.close();await assert.rejects(stream.completed,/closed|Runtime exited/);
});

test('runtime fault rejects an active stream after its first PCM',async()=>{
  let crash;
  const s=fixture(({send})=>{pcm(send);crash=()=>send({event:'error',message:'stream fault'});});
  try {
    const stream=s.synthesizeStream({text:'x'});await stream.next();crash();
    await assert.rejects(stream.completed,/stream fault/);
  }finally{await s.close();}
});

test('stream defaults to streaming inference and reserves immediately',async()=>{
  let streaming;
  const s=fixture(({command,send})=>{streaming=command.streaming;normal({command,send});});
  try {
    const stream=s.synthesizeStream({text:'x'});
    assert.throws(()=>s.synthesizeStream({text:'busy'}),/busy/);
    for await(const c of stream)assert.equal(c.requestId,1);
    assert.equal(streaming,true);
  }finally{await s.close();}
});

async function post(base,path,value) {return fetch(base+path,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(value)});}
test('HTTP rejects foreign authorities and keeps worker details out of responses',async()=>{
  let requests=0;
  const sentinel='PRIVATE-RUNTIME-DETAIL';
  const s=fixture(({send})=>{
    if(++requests===1){pcm(send);send({event:'done',fallbackReason:sentinel});}
    else send({event:'error',message:sentinel});
  });
  const service=await createLocalServer(s,{port:0});
  try {
    for(const headers of [{host:'foreign.example'},{origin:'https://foreign.example'}]){
      const status=await new Promise((resolve,reject)=>{
        const req=httpRequest(service.url+'/v1/audio/speech',{method:'POST',headers},res=>{
          res.resume();resolve(res.statusCode);
        });
        req.on('error',reject);req.end('{"input":"x"}');
      });
      assert.equal(status,403);
    }
    assert.equal(requests,0);
    const bad=await fetch(service.url+'/v1/audio/speech',{method:'POST',body:sentinel});
    assert.equal(bad.status,400);assert.ok(!(await bad.text()).includes(sentinel));
    await (await post(service.url,'/v1/audio/speech',{input:'x'})).arrayBuffer();
    const health=await (await fetch(service.url+'/health')).json();
    assert.equal(health.backend.lastFallbackReason,'Backend fallback');
    const fail=await post(service.url,'/v1/audio/speech',{input:'x'});
    assert.equal(fail.status,500);assert.ok(!(await fail.text()).includes(sentinel));
  } finally {await service.close();await s.close();}
});
test('HTTP health is generic; busy/cancel/PCM recovery use the same Session',async()=>{
  let requests=0;
  const s=fixture(({command,send})=>{if(command.cancel){send({event:'cancelled'});return;}requests++;pcm(send);if(requests>1)send({event:'done'});});
  const service=await createLocalServer(s,{port:0});
  try {
    const health=await(await fetch(service.url+'/health')).json();assert.equal(health.queueCapacity,0);assert.equal(JSON.stringify(health).includes('PRIVATE-PATH'),false);
    const first=await post(service.url,'/v1/audio/speech',{input:'long',request_id:'first',response_format:'pcm'});
    assert.equal(first.status,200);assert.equal(first.headers.get('x-request-id'),'first');const reader=first.body.getReader();assert.equal((await reader.read()).value.length,6);
    assert.equal((await post(service.url,'/v1/audio/speech',{input:'busy'})).status,409);
    assert.equal((await(await post(service.url,'/v1/audio/cancel',{request_id:'other'})).json()).cancelled,false);
    assert.equal((await(await post(service.url,'/v1/audio/cancel',{request_id:'first'})).json()).cancelled,true);
    await reader.read().catch(()=>{});
    for(let i=0;i<20;i++){if(!(await(await fetch(service.url+'/health')).json()).busy)break;await new Promise(r=>setTimeout(r,5));}
    const recovery=await post(service.url,'/v1/audio/speech',{input:'full',model:'default',voice:'default',seed:9001});
    assert.equal(recovery.status,200);assert.equal(Buffer.from(await recovery.arrayBuffer()).toString('base64'),'AQACAAMA');
    assert.equal((await post(service.url,'/v1/audio/speech',{input:'x',response_format:'mp3'})).status,400);
  } finally {await service.close();await s.close();}
});

test('HTTP client disconnect cancels only its request and permits reuse',async()=>{
  let requests=0,cancels=0;
  const s=fixture(({command,send})=>{if(command.cancel){cancels++;send({event:'cancelled'});return;}requests++;pcm(send);if(requests>1)send({event:'done'});});
  const service=await createLocalServer(s,{port:0});
  try {
    const response=await post(service.url,'/v1/audio/speech',{text:'cancel'});await response.body.cancel();
    for(let i=0;i<40;i++){if(cancels)break;await new Promise(r=>setTimeout(r,5));}
    assert.equal(cancels,1);
    for(let i=0;i<20;i++){if(!(await(await fetch(service.url+'/health')).json()).busy)break;await new Promise(r=>setTimeout(r,5));}
    const next=await post(service.url,'/v1/audio/speech',{text:'next'});assert.equal(next.status,200);assert.equal((await next.arrayBuffer()).byteLength,6);
  } finally {await service.close();await s.close();}
});

test('HTTP shutdown cancels pending speech but caller retains the Session',async()=>{
  let requests=0;
  const s=fixture(({command,send})=>{if(command.cancel){send({event:'cancelled'});return;}requests++;pcm(send);if(requests>1)send({event:'done'});});
  const service=await createLocalServer(s,{port:0});
  try {
    const response=await post(service.url,'/v1/audio/speech',{input:'pending'}),reader=response.body.getReader();await reader.read();
    await service.close();await reader.read().catch(()=>{});
    const stream=s.synthesizeStream({text:'recover'});let bytes=0;for await(const c of stream)bytes+=c.pcm.length;assert.equal(bytes,6);
  }finally{await service.close();await s.close();}
});

// Lifecycle faults must not advertise a ready model to an integrating application.
test('HTTP health and speech report an exited or closed worker without private details',async()=>{
  let crash;const s=fixture(({send,child})=>{pcm(send);send({event:'done'});crash=()=>child.kill();});
  const service=await createLocalServer(s,{port:0});
  try {
    const first=await post(service.url,'/v1/audio/speech',{input:'first'});await first.arrayBuffer();
    assert.equal(s.status,'ready');crash();await new Promise(r=>setImmediate(r));
    assert.equal(s.status,'failed');
    let response=await fetch(service.url+'/health');assert.equal(response.status,503);
    let health=await response.json();assert.equal(health.status,'failed');assert.equal(JSON.stringify(health).includes('PRIVATE-PATH'),false);
    assert.equal((await post(service.url,'/v1/audio/speech',{input:'after exit'})).status,503);
    await s.close();assert.equal(s.status,'closed');
    response=await fetch(service.url+'/health');assert.equal(response.status,503);health=await response.json();assert.equal(health.status,'closed');
  } finally {await service.close();await s.close();}
});
