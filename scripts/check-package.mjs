// MIT. Offline clean-source packaging and real installed-consumer check. No models.
import {mkdtemp,mkdir,readFile,writeFile,copyFile,symlink,rm,lstat} from 'node:fs/promises';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {tmpdir} from 'node:os';
import {resolve,join,dirname,relative,isAbsolute} from 'node:path';
import {fileURLToPath} from 'node:url';
import {files} from '../portable/files.mjs';
const root=resolve(dirname(fileURLToPath(import.meta.url)),'..');
const scratch=await mkdtemp(join(tmpdir(),'sovitskit-package-')),source=join(scratch,'source'),consumer=join(scratch,'consumer');
const exec=promisify(execFile),npm=process.env.npm_execpath??join(dirname(process.execPath),'node_modules/npm/bin/npm-cli.js');
const run=(args,cwd)=>exec(process.execPath,args,{cwd,windowsHide:true,maxBuffer:2*1024*1024,env:{...process.env,npm_config_cache:join(root,'.sovitskit/cache/npm-audit'),npm_config_offline:'true',npm_config_audit:'false',npm_config_fund:'false'}});
try {
  await mkdir(source);await mkdir(consumer);
  const pkg=JSON.parse(await readFile(join(root,'package.json'),'utf8'));
  const roots=new Set(['src','python','patches','portable','requirements','docs','licenses','scripts','native']);
  const selected=await files(root,(path,isDir)=>{
    const top=path.split('/')[0];
    if(isDir)return roots.has(top);
    if(['package.json','package-lock.json','tsconfig.json','README.md','LICENSE','THIRD_PARTY_NOTICES.md'].includes(path))return true;
    if(top==='src')return path.endsWith('.ts');
    // Copy only files actually selected by the npm allowlist; never state or experiments.
    return pkg.files.some(pattern=>{const escaped=pattern.replace(/[.+?^${}()|[\]\\]/g,'\\$&').replaceAll('*','[^/]*');return new RegExp('^'+escaped+'$').test(path);});
  });
  for(const path of selected){const target=join(source,path);await mkdir(dirname(target),{recursive:true});await copyFile(join(root,path),target);}
  await symlink(join(root,'node_modules'),join(source,'node_modules'),process.platform==='win32'?'junction':'dir');
  // The source starts with NO dist/. npm pack must invoke prepack/build itself.
  const packed=JSON.parse((await run([npm,'pack','--json','--pack-destination',scratch],source)).stdout)[0];
  if(!packed.files.some(f=>f.path==='dist/index.js')||!packed.files.some(f=>f.path==='dist/index.d.ts'))throw Error('Clean pack omitted SDK output');
  for(const path of ['python/wasapi_player.py','requirements/playback.txt','python/igpu_tuning.py','python/vulkan_igpu.py']){
    if(!packed.files.some(file=>file.path===path))throw Error('Clean pack omitted '+path);
  }
  await writeFile(join(consumer,'package.json'),JSON.stringify({name:'sovitskit-package-consumer',private:true,type:'module'}));
  await run([npm,'install','--offline','--ignore-scripts','--no-audit','--no-fund',join(scratch,packed.filename)],consumer);
  await run(['--input-type=module','-e',`import assert from 'node:assert/strict';import {Session,WasapiPlayer,loadConfig,doctor,init,createLocalServer}from 'sovitskit';for(const f of [Session,WasapiPlayer,loadConfig,doctor,init,createLocalServer])assert.equal(typeof f,'function');`],consumer);
  await run([join(consumer,'node_modules/sovitskit/dist/cli.js'),'--help'],consumer);
  await run([join(consumer,'node_modules/sovitskit/dist/cli.js'),'init'],consumer);
  const generated=JSON.parse(await readFile(join(consumer,'sovitskit.local.json'),'utf8'));
  if(isAbsolute(generated.python)||!generated.reference.text.trim())throw Error('Consumer init did not create a relative config');
  await writeFile(join(consumer,'consumer.ts'),`import {type Request,type Session,type SynthesisStream,createLocalServer}from 'sovitskit';const request:Request={text:'hello',seed:9001};async function use(s:Session){const stream:SynthesisStream=s.synthesizeStream(request);for await(const c of stream){const data:Buffer=c.pcm;console.log(c.sampleRate,data.length);}await stream.completed;await(await createLocalServer(s,{port:0})).close();}void use;`);
  await run([join(root,'node_modules/typescript/bin/tsc'),'--noEmit','--strict','--target','ES2022','--module','NodeNext','--moduleResolution','NodeNext','--types','node','--typeRoots',join(root,'node_modules/@types'),'consumer.ts'],consumer);
  console.log(JSON.stringify({cleanSourceBuild:true,offlineOwnTarballInstall:true,esm:true,cliHelpAndInit:true,typescript:true,packageFiles:packed.files.length,packageBytes:packed.size,modelLoaded:false,externalDependenciesDownloaded:false}));
} finally {
  // Verify the absolute deletion target and remove the owned junction first.
  const rel=relative(resolve(tmpdir()),scratch);if(!rel||rel.startsWith('..')||isAbsolute(rel))throw Error('Refusing cleanup outside temp');
  const link=join(source,'node_modules');if(await lstat(link).then(s=>s.isSymbolicLink(),()=>false))await rm(link);
  await rm(scratch,{recursive:true,force:true});
}
