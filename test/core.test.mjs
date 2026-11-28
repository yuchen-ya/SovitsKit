import test from 'node:test';
import {execFileSync,spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { init, loadConfig, doctor } from '../dist/index.js';
import { validateConfig } from '../dist/config.js';
import { wavHeader } from '../dist/wav.js';

test('init creates isolated state and preserves existing configuration', async () => {
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-test-'));
  try { const file=await init(dir); const original=await readFile(file,'utf8'); const c=await loadConfig(file); assert.equal(c.device,'cpu'); assert.ok(c.source.startsWith(resolve(dir,'.sovitskit'))); await assert.rejects(init(dir), /EEXIST/); assert.equal(await readFile(file,'utf8'),original); const checks=await doctor(c); assert.ok(checks.every(p=>!p.exists)); } finally { await rm(dir,{recursive:true,force:true}); }
});
test('reject unavailable backend and malformed paths before starting a process', async () => {
  assert.throws(()=>validateConfig({schemaVersion:1,backend:'tensorrt'}),/not implemented/);
  assert.throws(()=>validateConfig({schemaVersion:1,backend:'python',device:'cpu',python:'relative.exe'}),/absolute/);
});
test('reject invalid configuration JSON without touching it', async () => {
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-test-'));
  try { const p=resolve(dir,'broken.json'); await writeFile(p,'{"schemaVersion":'); await assert.rejects(loadConfig(p)); assert.equal(await readFile(p,'utf8'),'{"schemaVersion":'); } finally { await rm(dir,{recursive:true,force:true}); }
});
test('relative configuration remains relocatable and rejects impossible device combinations',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-test-'));
  try {const p=await init(dir); const raw=JSON.parse(await readFile(p,'utf8')); assert.equal(raw.python.startsWith('.sovitskit'),true); const c=await loadConfig(p); c.acceleration='cuda-graph'; assert.throws(()=>validateConfig(c),/requires device=cuda/); c.device='cuda'; validateConfig(c); c.acceleration='none'; c.device='cpu'; c.g2pwDevice='cuda'; assert.throws(()=>validateConfig(c),/CPU mode/);} finally{await rm(dir,{recursive:true,force:true});}
});
test('refuse an external source tree that upstream might write into',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-test-'));
  try { const c=await loadConfig(await init(dir)); c.source=resolve(dir,'another-project'); assert.throws(()=>validateConfig(c),/dedicated copy/); } finally {await rm(dir,{recursive:true,force:true});}
});

test('persistent reference cache resolves locally and cannot write outside state cache',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-reference-config-'));
  try {
    const p=await init(dir),raw=JSON.parse(await readFile(p,'utf8'));raw.referenceFeaturesDirectory='.sovitskit/cache/reference/voice-v1';
    await writeFile(p,JSON.stringify(raw));const c=await loadConfig(p);
    assert.equal(c.referenceFeaturesDirectory,resolve(dir,'.sovitskit/cache/reference/voice-v1'));
    c.referenceFeaturesDirectory=resolve(dir,'user-models');assert.throws(()=>validateConfig(c),/inside stateDir\/cache/);
  }finally{await rm(dir,{recursive:true,force:true});}
});
test('WAV header represents actual PCM16 length and duration',()=>{
  const h=wavHeader(64000,32000); assert.equal(h.length,44); assert.equal(h.toString('ascii',0,4),'RIFF'); assert.equal(h.readUInt32LE(4),64036); assert.equal(h.readUInt32LE(24),32000); assert.equal(h.readUInt32LE(28),64000); assert.equal(h.readUInt32LE(40),64000);
});
test('WAV rejects empty, misaligned and overflowing audio',()=>{
  for(const n of [0,3,2**32,NaN,-2]) assert.throws(()=>wavHeader(n,32000)); assert.throws(()=>wavHeader(2,0));
});
test('partial TensorRT requires CUDA and an explicit resolved engine path',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-test-'));
  try{const c=await loadConfig(await init(dir));c.device='cuda';c.acceleration='trt-speaker';assert.throws(()=>validateConfig(c),/trtSpeakerEngine/);c.trtSpeakerEngine=resolve(dir,'speaker.plan');validateConfig(c);c.device='cpu';assert.throws(()=>validateConfig(c),/requires device=cuda/);}finally{await rm(dir,{recursive:true,force:true});}
});

test('GPT TensorRT requires CUDA and an explicit resolved engine directory',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-test-'));
  try{const c=await loadConfig(await init(dir));c.device='cuda';c.acceleration='trt-gpt';assert.throws(()=>validateConfig(c),/trtGptDirectory/);c.trtGptDirectory=resolve(dir,'gpt');c.cacheSpeaker=true;validateConfig(c);c.device='cpu';assert.throws(()=>validateConfig(c),/requires device=cuda/);c.device='cuda';c.cacheSpeaker='yes';assert.throws(()=>validateConfig(c),/cacheSpeaker/);}finally{await rm(dir,{recursive:true,force:true});}
});

test('combined TensorRT requires both engine directories',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-test-'));
  try{const c=await loadConfig(await init(dir));c.device='cuda';c.acceleration='trt-gpt-sovits';c.trtGptDirectory=resolve(dir,'gpt');assert.throws(()=>validateConfig(c),/trtSovitsDirectory/);c.trtSovitsDirectory=resolve(dir,'voice');validateConfig(c);}finally{await rm(dir,{recursive:true,force:true});}
});

test('init appends private ignore rules while preserving user rules',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-ignore-'));
  try {
    await writeFile(resolve(dir,'.gitignore'),'user-rule');await init(dir);
    const rules=await readFile(resolve(dir,'.gitignore'),'utf8');
    execFileSync('git',['init','--quiet',dir],{windowsHide:true});
    const ignored=execFileSync('git',['check-ignore','--no-index','sovitskit.local.json','.sovitskit/engines/private.plan'],{cwd:dir,encoding:'utf8',windowsHide:true}).trim().split(/\r?\n/);
    assert.deepEqual(ignored,['sovitskit.local.json','.sovitskit/engines/private.plan']);
    assert.ok(rules.startsWith('user-rule\n'));assert.ok(rules.includes('/.sovitskit/\n/sovitskit.local.json\n'));
    await assert.rejects(init(dir),/EEXIST/);assert.equal(await readFile(resolve(dir,'.gitignore'),'utf8'),rules);
  } finally {await rm(dir,{recursive:true,force:true});}
});

test('CLI rejects service addresses before attempting model or Python initialization',async()=>{
  const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-serve-options-'));
  try {
    await init(dir);
    for(const args of [['--port','65536'],['--port','NaN'],['--host','0.0.0.0']]) {
      const result=spawnSync(process.execPath,[resolve('dist/cli.js'),'serve',...args],{cwd:dir,encoding:'utf8',windowsHide:true});
      assert.equal(result.status,1);assert.match(result.stderr,/Invalid port|loopback/);assert.doesNotMatch(result.stderr,/Missing runtime assets/);
    }
  } finally {await rm(dir,{recursive:true,force:true});}
});

test('CLI engine preparation rejects missing local assets before running upstream download-capable code',async()=>{
 const dir=await mkdtemp(resolve(tmpdir(),'sovitskit-prepare-assets-'));
 try {
  const file=await init(dir),raw=JSON.parse(await readFile(file,'utf8'));raw.device='cuda';raw.python=process.execPath;await writeFile(file,JSON.stringify(raw));
  for(const command of ['prepare-trt-gpt','prepare-trt-sovits','prepare-trt-speaker']){
   const result=spawnSync(process.execPath,[resolve('dist/cli.js'),command,'--out','new-engine'],{cwd:dir,encoding:'utf8',windowsHide:true});
   assert.equal(result.status,1);assert.match(result.stderr,/Missing runtime assets/);
  }
  // Even when trt-gpt-sovits is already configured, prepare-trt-* must not list unbuilt .plan files as missing prerequisites.
  raw.acceleration='trt-gpt-sovits';raw.trtGptDirectory='.sovitskit/engines/gpt';raw.trtSovitsDirectory='.sovitskit/engines/sovits';
  await writeFile(file,JSON.stringify(raw));
  const trtResult=spawnSync(process.execPath,[resolve('dist/cli.js'),'prepare-trt-gpt','--out','new-gpt'],{cwd:dir,encoding:'utf8',windowsHide:true});
  assert.equal(trtResult.status,1);assert.match(trtResult.stderr,/Missing runtime assets/);assert.doesNotMatch(trtResult.stderr,/gpt\/transformer\.plan|sovits\/flow_decoder\.plan/);
 } finally {await rm(dir,{recursive:true,force:true});}
});
