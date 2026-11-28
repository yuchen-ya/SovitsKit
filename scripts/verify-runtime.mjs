// MIT. Verify a complete relative-path runtime manifest; no writes to the runtime.
import {readFile,readdir,lstat} from 'node:fs/promises';
import {createReadStream} from 'node:fs';
import {createHash} from 'node:crypto';
import {resolve,relative,join,isAbsolute} from 'node:path';
const [manifestArg,runtimeArg]=process.argv.slice(2),root=resolve(runtimeArg),manifest=JSON.parse(await readFile(manifestArg,'utf8'));
if(!Array.isArray(manifest.files)||!manifest.files.length)throw Error('Expected a populated file manifest');
const expected=new Set(manifest.files.map(f=>f.path));if(expected.size!==manifest.files.length)throw Error('Duplicate manifest paths');
let cursor=0,bytes=0;
async function worker(){for(;;){const index=cursor++;if(index>=manifest.files.length)return;const file=manifest.files[index],path=resolve(root,file.path),rel=relative(root,path);
 if(!rel||rel.startsWith('..')||isAbsolute(rel))throw Error('Manifest path escapes runtime');
 const stat=await lstat(path);if(!stat.isFile()||stat.isSymbolicLink()||stat.size!==file.bytes)throw Error('File type/size changed: '+file.path);
 const hash=createHash('sha256');for await(const data of createReadStream(path))hash.update(data);
 if(hash.digest('hex')!==file.sha256)throw Error('File hash changed: '+file.path);bytes+=stat.size;
}}
await Promise.all(Array.from({length:4},worker));let count=0;
async function scan(path=''){for(const entry of await readdir(join(root,path),{withFileTypes:true})){
 const name=join(path,entry.name);if(entry.isSymbolicLink())throw Error('Unexpected link: '+name);
 if(entry.isDirectory())await scan(name);else if(entry.isFile()){count++;if(!expected.has(name.replaceAll('\\','/')))throw Error('Unexpected runtime file: '+name);}else throw Error('Unexpected runtime entry');
}}
await scan();if(bytes!==manifest.bytes||count!==expected.size)throw Error('Runtime totals changed');
console.log(JSON.stringify({verified:true,files:count,bytes,unexpectedFiles:0}));
