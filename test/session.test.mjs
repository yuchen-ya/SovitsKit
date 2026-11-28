// Mock process/pipe fault tests only. These do not generate neural speech.
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { mkdtemp, readdir, readFile, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { Session } from '../dist/index.js';

async function fixture(run) {
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-pipe-'));
  const child=new EventEmitter(); child.stdin=new PassThrough(); child.stdout=new PassThrough(); child.stderr=new PassThrough();
  let ended=false;
  child.kill=()=>{if(!ended){ended=true;child.stdout.end();child.stderr.end();queueMicrotask(()=>child.emit('close',0,null));}return true;};
  child.stdin.once('finish',()=>child.kill());
  child.stdin.on('data',line=>{const command=JSON.parse(line.toString());const send=e=>child.stdout.write(JSON.stringify({id:command.id??command.cancel,...e})+'\n');setImmediate(()=>run({child,send,command}));});
  // Runtime-private dependency injection; not a public Session API.
  const session=new Session({source:dir,stateDir:dir,threads:1,timeoutMs:1000,device:'cpu'},child);
  return {dir,session,out:resolve(dir,'voice.wav'),cleanup:async()=>{await session.close();await rm(dir,{recursive:true,force:true});}};
}
for(const [name,events,error] of [
  ['done without PCM',[{event:'done'}],/without PCM/],
  ['invalid sampleRate',[{event:'pcm',sampleRate:0,data:'AAA='},{event:'done'}],/sampleRate/],
  ['malformed base64',[{event:'pcm',sampleRate:32000,data:'!!!'},{event:'done'}],/base64/],
  ['odd PCM bytes',[{event:'pcm',sampleRate:32000,data:'AA=='},{event:'done'}],/Invalid PCM/],
  ['changing rate',[{event:'pcm',sampleRate:32000,data:'AAA='},{event:'pcm',sampleRate:16000,data:'AAA='}],/Invalid PCM/],
]) test(name,async()=>{const f=await fixture(({send})=>events.forEach(send));try{await assert.rejects(f.session.synthesize({text:'test'},f.out),error);assert.deepEqual(await readdir(f.dir),[]);}finally{await f.cleanup();}});
test('early process close rejects and removes partial audio',async()=>{const f=await fixture(({child,send})=>{send({event:'pcm',sampleRate:32000,data:'AAA='});child.kill();});try{await assert.rejects(f.session.synthesize({text:'test'},f.out),/Runtime exited/);assert.deepEqual(await readdir(f.dir),[]);}finally{await f.cleanup();}});
test('buffered PCM/done survives immediate clean process close',async()=>{const f=await fixture(({child,send})=>{send({event:'pcm',sampleRate:32000,data:'AAA='});send({event:'done'});child.kill();});try{const m=await f.session.synthesize({text:'test'},f.out);assert.equal(m.pcmBytes,2);assert.equal((await readFile(f.out)).length,46);}finally{await f.cleanup();}});
test('close cancels a pending request and forbids reuse',async()=>{const f=await fixture(()=>{});try{const pending=f.session.synthesize({text:'test'},f.out);const rejected=assert.rejects(pending,/closed|Runtime exited/);await new Promise(r=>setTimeout(r,20));await f.session.close();await rejected;await assert.rejects(f.session.synthesize({text:'test'},f.out),/closed|Runtime exited/);assert.deepEqual(await readdir(f.dir),[]);}finally{await f.cleanup();}});
test('invalid JSON aborts the owned child and removes partial output',async()=>{const f=await fixture(({child})=>child.stdout.write('broken-json\n'));try{await assert.rejects(f.session.synthesize({text:'test'},f.out),/JSON/i);assert.deepEqual(await readdir(f.dir),[]);}finally{await f.cleanup();}});
test('existing user audio is preserved when publication fails',async()=>{const f=await fixture(({send})=>{send({event:'pcm',sampleRate:32000,data:'AAA='});send({event:'done'});});try{await writeFile(f.out,'user audio');await assert.rejects(f.session.synthesize({text:'test'},f.out),/EEXIST/);assert.equal(await readFile(f.out,'utf8'),'user audio');assert.deepEqual(await readdir(f.dir),['voice.wav']);}finally{await f.cleanup();}});

test('request-only cancel removes partial PCM and reuses the same child without old audio',async()=>{
  let started; const ready=new Promise(r=>{started=r}); let requests=0; let controls=0;
  const f=await fixture(({send,command})=>{
    if(command.cancel){controls++;send({event:'cancelled'});return;}
    requests++;send({event:'pcm',sampleRate:32000,data:requests===1?'AAA=':'AQACAAMA'});
    if(requests===1)started();else send({event:'done'});
  });
  try{
    const first=f.session.synthesize({text:'cancel'},f.out);const rejected=assert.rejects(first,{name:'AbortError'});await ready;
    const a=f.session.cancel();const b=f.session.cancel();assert.equal(a,b);assert.equal(await a,true);await rejected;
    assert.deepEqual(await readdir(f.dir),[]);assert.equal(controls,1);
    const result=await f.session.synthesize({text:'recover'},f.out);assert.equal(result.pcmBytes,6);
    assert.deepEqual((await readFile(f.out)).subarray(44),Buffer.from('AQACAAMA','base64'));
    assert.equal(await f.session.cancel(),false);assert.equal(requests,2);
  }finally{await f.cleanup();}
});

test('cancel before dispatch creates no runtime request and preserves reuse',async()=>{
  let requests=0;const f=await fixture(({send})=>{requests++;send({event:'pcm',sampleRate:32000,data:'AAA='});send({event:'done'});});
  try{const first=f.session.synthesize({text:'cancel'},f.out);const rejected=assert.rejects(first,{name:'AbortError'});assert.equal(await f.session.cancel(),true);await rejected;assert.equal(requests,0);assert.deepEqual(await readdir(f.dir),[]);await f.session.synthesize({text:'recover'},f.out);assert.equal(requests,1);}finally{await f.cleanup();}
});

test('stale request PCM is rejected before it can contaminate output',async()=>{
  const f=await fixture(({send})=>{send({event:'pcm',id:999,sampleRate:32000,data:'AAA='});send({event:'done'});});
  try{await assert.rejects(f.session.synthesize({text:'test'},f.out),/request id mismatch/);assert.deepEqual(await readdir(f.dir),[]);}finally{await f.cleanup();}
});
