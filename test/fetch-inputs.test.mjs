import test from 'node:test';import assert from 'node:assert/strict';
import {readFileSync,mkdtempSync,writeFileSync,rmSync,lstatSync} from 'node:fs';import {resolve,join,dirname,basename} from 'node:path';import {tmpdir} from 'node:os';import {execFileSync} from 'node:child_process';
const cpu=JSON.parse(readFileSync('requirements/cpu-inputs.sources.json')),gpu=JSON.parse(readFileSync('requirements/gpu-inputs.sources.json'));
test('published input catalogues exactly cover CPU/CUDA/TRT hash locks',()=>{
 for(const profile of ['cpu','cuda128','trt-cu13']){
  let all=new Map(cpu.files.map(x=>[x.name,x]));if(profile!=='cpu')for(const x of gpu.files)all.set(x.name,x);
  const selected=profile==='cpu'?cpu.files:gpu.profiles[profile].inputs.map(n=>all.get(n));assert(selected.every(Boolean));
  const rows=readFileSync(`requirements/${profile==='cpu'?'cpu':profile}-inputs.lock.txt`,'utf8').split(/\r?\n/).filter(x=>x&&!x.startsWith('#'));
  assert.equal(rows.length,selected.length);for(const x of selected){assert(rows.some(line=>line.startsWith(x.name+'==')&&line.endsWith('--hash=sha256:'+x.sha256)),x.name);assert(x.url.startsWith('https://'));}
 }
});
function temporary(fn){const root=mkdtempSync(join(tmpdir(),'sovitskit-input-test-'));try{fn(root);}finally{assert.equal(dirname(resolve(root)),resolve(tmpdir()));assert(basename(root).startsWith('sovitskit-input-test-'));assert(!lstatSync(root).isSymbolicLink());rmSync(root,{recursive:true,force:true});}}
function run(args){return execFileSync(process.execPath,['scripts/fetch-inputs.mjs',...args],{encoding:'utf8',windowsHide:true,stdio:'pipe'});}
test('input fetch refuses a mismatched existing file and preserves its bytes',()=>temporary(root=>{
 const e=cpu.files.find(x=>x.name==='wheel'),file=join(root,e.filename);writeFileSync(file,'user bytes');assert.throws(()=>run(['--profile','cpu','--only','wheel','--out',root]),/Existing input differs/);assert.equal(readFileSync(file,'utf8'),'user bytes');
}));
test('input fetch rejects insufficient explicit budget before a network request',()=>temporary(root=>{
 assert.throws(()=>run(['--profile','cuda128','--only','torch','--out',root,'--download','--max-download-bytes','1']),/Explicit download budget is insufficient/);
}));

test('reference input locks use CPython 3.11 binaries and a self-contained Windows SoundFile wheel',()=>{
 assert.match(cpu.platform,/CPython 3\.11/);assert.match(cpu.files.find(x=>x.name==='torch').filename,/cp311-cp311-win_amd64/);
 assert.match(cpu.files.find(x=>x.name==='soundfile').filename,/-win_amd64\.whl$/);
 for(const e of [...cpu.files,...gpu.files])assert.doesNotMatch(e.filename,/cp310-cp310|manylinux|macosx/);
});
