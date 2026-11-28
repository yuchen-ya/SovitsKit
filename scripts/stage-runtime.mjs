// MIT. Private, offline, byte-verified copy of an existing owned runtime; no installs.
import {lstat,readdir,mkdir,copyFile,writeFile} from 'node:fs/promises';
import {constants,createReadStream} from 'node:fs';
import {resolve,relative,join,isAbsolute} from 'node:path';
import {createHash} from 'node:crypto';
const [sourceArg,destinationArg]=process.argv.slice(2);
if(!sourceArg||!destinationArg)throw Error('Usage: stage-runtime SOURCE_PYTHON_DIRECTORY NEW_STAGING_DIRECTORY');
const source=resolve(sourceArg),destination=resolve(destinationArg);
const within=(parent,child)=>{const r=relative(parent,child);return !r||(!r.startsWith('..')&&!isAbsolute(r));};
if(within(source,destination)||within(destination,source))throw Error('Source and staging must be separate trees');
for(const file of ['python.exe','Lib','sovitskit-runtime.json'])await lstat(join(source,file));
const files=[];
async function scan(path=''){
  for(const entry of await readdir(join(source,path),{withFileTypes:true})){
    const name=join(path,entry.name),stat=await lstat(join(source,name));
    if(stat.isSymbolicLink())throw Error('Refusing reparse/symbolic-link entry: '+name);
    if(stat.isDirectory())await scan(name);else if(stat.isFile())files.push({path:name,bytes:stat.size});else throw Error('Unsupported entry: '+name);
  }
}
await scan();files.sort((a,b)=>a.path.localeCompare(b.path));
await mkdir(destination);await mkdir(join(destination,'python'));
const total=files.reduce((n,f)=>n+f.bytes,0);let cursor=0,done=0;
console.log(JSON.stringify({stage:'copying',files:files.length,bytes:total}));
async function digest(path){const hash=createHash('sha256');for await(const bytes of createReadStream(path))hash.update(bytes);return hash.digest('hex');}
async function worker(){
  for(;;){const index=cursor++;if(index>=files.length)return;const file=files[index],from=join(source,file.path),to=join(destination,'python',file.path);
    const hash=await digest(from);await mkdir(resolve(to,'..'),{recursive:true});await copyFile(from,to,constants.COPYFILE_EXCL);
    if(await digest(to)!==hash)throw Error('Copied bytes changed: '+file.path);
    file.sha256=hash;file.path=file.path.replaceAll('\\','/');done++;if(done%1000===0)console.log(JSON.stringify({stage:'copying',done,files:files.length}));
  }
}
await Promise.all(Array.from({length:4},worker));
const manifest={schemaVersion:1,status:'private-observed-runtime-copy; not a verified upstream artifact lock or redistribution approval',files,bytes:total,sourceAndCopyHashesMatched:true};
await writeFile(join(destination,'runtime-files.sha256.json'),JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({stage:'complete',files:files.length,bytes:total,sourceAndCopyHashesMatched:true}));
