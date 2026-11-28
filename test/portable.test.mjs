import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,symlink} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {copy,files,inside,verify,hash} from '../portable/files.mjs';

test('portable inventory detects corruption and unexpected files; import never overwrites',async()=>{
 const root=await mkdtemp(join(tmpdir(),'sovitskit-portable-'));
 try{
  const source=join(root,'source'),dest=join(root,'dest');await mkdir(source);await mkdir(dest);await writeFile(join(source,'file'),'audio-free code');
  const entries=[];await copy(join(source,'file'),join(dest,'file'),'MIT',entries,dest);
  await verify(dest,{files:entries},{exact:true});
  await assert.rejects(copy(join(source,'file'),join(dest,'file'),'MIT',[],dest),{code:'EEXIST'});
  await writeFile(join(dest,'other'),'unexpected');await assert.rejects(verify(dest,{files:entries},{exact:true}),/Unlisted/);
  await writeFile(join(dest,'file'),'changed');await assert.rejects(verify(dest,{files:entries}),/validation failed/);
 }finally{await rm(root,{recursive:true,force:true});}
});
test('local prepare uses relative imports, excludes private source state and refuses a second prepare',async()=>{
 const root=await mkdtemp(join(tmpdir(),'sovitskit-prepare-'));
 try{
  const kit=join(root,'kit'),python=join(root,'python'),origin=join(root,'origin-state'),source=join(origin,'runtimes/source');
  for(const p of [join(kit,'portable'),join(kit,'dist'),python,join(source,'GPT_SoVITS'),join(source,'.sovitskit'),join(root,'bert'),join(root,'hubert')])await mkdir(p,{recursive:true});
  for(const name of await files('dist'))if(name.endsWith('.js'))await copy('dist/'+name,join(kit,'dist',name),'test',[],kit);
  for(const name of ['kit.mjs','files.mjs'])await copy('portable/'+name,join(kit,'portable',name),'test',[],kit);
  await writeFile(join(python,'python.exe'),'fake interpreter; filesystem test only');
  await writeFile(join(python,'sovitskit-runtime.json'),JSON.stringify({packages:[]}));
  const list=[];for(const name of await files(python)){const path=join(python,name);list.push({path:name,bytes:(await readFile(path)).length,sha256:await hash(path)});}
  await writeFile(join(root,'runtime-files.sha256.json'),JSON.stringify({files:list}));
  await writeFile(join(source,'LICENSE'),'MIT test fixture');await writeFile(join(source,'config.py'),'# fixture');
  await writeFile(join(source,'.sovitskit/secret'),'must stay private');await writeFile(join(source,'GPT_SoVITS/private.wav'),'must not copy');
  for(const name of ['voice.ckpt','voice.pth','reference.wav'])await writeFile(join(root,name),'explicit fake asset');
  await writeFile(join(root,'bert/config.json'),'{}');await writeFile(join(root,'hubert/config.json'),'{}');
  const config={schemaVersion:1,backend:'python',device:'cpu',g2pwDevice:'cpu',bertDevice:'cpu',bertCpuDtype:'bf16',retainCudaCache:true,python:join(python,'python.exe'),source,stateDir:origin,models:{gpt:join(root,'voice.ckpt'),sovits:join(root,'voice.pth'),bert:join(root,'bert'),hubert:join(root,'hubert')},reference:{audio:join(root,'reference.wav'),text:'fixture',language:'en'},threads:1,timeoutMs:1000};
  const configPath=join(root,'input.local.json');await writeFile(configPath,JSON.stringify(config));
  const run=()=>promisify(execFile)(process.execPath,[join(kit,'portable/kit.mjs'),'prepare','--from',configPath],{windowsHide:true});
  const result=await run();assert.match(result.stdout,/"prepared":true/);
  const generated=JSON.parse(await readFile(join(kit,'sovitskit.local.json'),'utf8'));
  assert.equal(generated.python,'../python/python.exe');assert.equal(generated.models.gpt,'state/models/gpt.ckpt');
  assert.equal(generated.g2pwDevice,'cpu');assert.equal(generated.bertDevice,'cpu');assert.equal(generated.bertCpuDtype,'bf16');assert.equal(generated.retainCudaCache,true);
  const imported=await files(join(kit,'state'));assert.ok(!imported.some(n=>n.includes('secret')||n.includes('private.wav')));
  await assert.rejects(run(),e=>/Refusing to overwrite/.test(e.stderr));
  assert.equal(await readFile(join(source,'.sovitskit/secret'),'utf8'),'must stay private');
 }finally{await rm(root,{recursive:true,force:true});}
});
test('portable inventories reject escaped, duplicate and linked paths',async()=>{
 const root=await mkdtemp(join(tmpdir(),'sovitskit-portable-'));
 try{
  assert.throws(()=>inside(root,'../escape'),/inside/);await writeFile(join(root,'file'),'data');
  const entry={path:'file',bytes:4,sha256:await hash(join(root,'file'))};
  await assert.rejects(verify(root,{files:[entry,entry]}),/duplicate/);
  await assert.rejects(verify(root,{files:[{...entry,path:'../escape'}]}),/inside/);
  const linked=join(root,'linked');await symlink(root,linked,process.platform==='win32'?'junction':'dir');
  await assert.rejects(files(root),/Links/);
 }finally{await rm(root,{recursive:true,force:true});}
});
