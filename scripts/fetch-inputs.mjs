// MIT. Explicit software input fetching; no models, installation or TLS overrides.
import {readFile,mkdir,lstat,statfs,copyFile,link,unlink} from 'node:fs/promises';
import {constants,createWriteStream} from 'node:fs';
import {resolve,basename} from 'node:path';
import {fileURLToPath} from 'node:url';
import {Readable,Transform} from 'node:stream';
import {pipeline} from 'node:stream/promises';
import {createHash} from 'node:crypto';
import {hash,inside} from '../portable/files.mjs';
const options=new Map();const reuse=[];
for(let i=2;i<process.argv.length;i++){
 const k=process.argv[i];if(k==='--download'){options.set(k,true);continue;}
 if(!['--profile','--out','--max-download-bytes','--reuse-house','--only'].includes(k)||!process.argv[i+1])throw Error('Expected --profile cpu|cuda128|trt-cu13 --out DIRECTORY [--download --max-download-bytes N] [--reuse-house DIRECTORY] [--only PACKAGE]');
 const v=process.argv[++i];if(k==='--reuse-house')reuse.push(resolve(v));else options.set(k,v);
}
if(process.env.NODE_TLS_REJECT_UNAUTHORIZED==='0')throw Error('TLS verification must remain enabled');
const profile=options.get('--profile'),out=resolve(options.get('--out')??'');
if(!['cpu','cuda128','trt-cu13'].includes(profile)||!options.has('--out'))throw Error('Explicit --profile and --out are required');
const root=fileURLToPath(new URL('../requirements/',import.meta.url));
const cpu=JSON.parse(await readFile(resolve(root,'cpu-inputs.sources.json'),'utf8'));
let entries=cpu.files;
if(profile!=='cpu'){
 const gpu=JSON.parse(await readFile(resolve(root,'gpu-inputs.sources.json'),'utf8')),all=new Map(entries.map(x=>[x.name,x]));
 for(const x of gpu.files)all.set(x.name,x);
 entries=gpu.profiles[profile].inputs.map(n=>{if(!all.has(n))throw Error('Missing published input '+n);return all.get(n);});
}
if(options.has('--only')){entries=entries.filter(x=>x.name===options.get('--only'));if(!entries.length)throw Error('Package is not a member of selected profile');}
const hosts=new Set(['files.pythonhosted.org','download.pytorch.org','download-r2.pytorch.org','pypi.nvidia.com']);
function official(url){const u=new URL(url);if(u.protocol!=='https:'||!hosts.has(u.hostname))throw Error('Artifact must use its official HTTPS source');}
async function regular(path,e){let s;try{s=await lstat(path);}catch(error){if(error.code==='ENOENT')return false;throw error;}if(!s.isFile()||s.isSymbolicLink()||s.size!==e.bytes||await hash(path)!==e.sha256)throw Error('Existing input differs; refusing overwrite: '+path);return true;}
const records=[];
for(const e of entries){
 if(basename(e.filename)!==e.filename||/[\\/:]/.test(e.filename)||!Number.isSafeInteger(e.bytes)||e.bytes<=0||!/^[a-f0-9]{64}$/.test(e.sha256))throw Error('Invalid published input');
 official(e.url);const dest=inside(out,e.filename);let source=await regular(dest,e)?'existing':null;
 if(!source)for(const dir of reuse)if(await regular(inside(dir,e.filename),e)){source=inside(dir,e.filename);break;}
 records.push({e,dest,source});
}
const needed=records.filter(x=>!x.source).reduce((n,x)=>n+x.e.bytes,0),budget=Number(options.get('--max-download-bytes')??0);
if(!Number.isSafeInteger(budget)||budget<0)throw Error('Invalid explicit download budget');
console.log(JSON.stringify({profile,files:entries.length,inputBytes:entries.reduce((n,x)=>n+x.bytes,0),downloadBytes:needed,missing:records.filter(x=>!x.source).map(x=>({filename:x.e.filename,bytes:x.e.bytes,url:x.e.url})),scope:'Original pip inputs only; not Python/native/model lock or binary redistribution approval'}));
if(!options.get('--download')){process.exitCode=0;}else{
 if(needed>budget)throw Error('Explicit download budget is insufficient: '+needed);
 await mkdir(out,{recursive:true});if((await lstat(out)).isSymbolicLink())throw Error('Output must not be a link');
 const free=await statfs(out);if(free.bavail*free.bsize<needed+256*1024*1024)throw Error('Insufficient free space plus safety margin');
 for(const {e,dest,source}of records){
  if(source==='existing')continue;
  if(source){await copyFile(source,dest,constants.COPYFILE_EXCL);if(await hash(dest)!==e.sha256)throw Error('Cached import changed');continue;}
  const partial=dest+'.part';try{await lstat(partial);throw Error('Interrupted partial exists; inspect it first: '+partial);}catch(error){if(error.code!=='ENOENT')throw error;}
  const started=performance.now(),response=await fetch(e.url,{signal:AbortSignal.timeout(30*60*1000)});official(response.url);
  if(!response.ok||!response.body)throw Error('Official source returned '+response.status);
  let bytes=0,last=started;const sha=createHash('sha256');
  const check=new Transform({transform(chunk,encoding,cb){bytes+=chunk.length;if(bytes>e.bytes)return cb(Error('Input exceeds declared size'));sha.update(chunk);const now=performance.now();if(now-last>10000){console.log(JSON.stringify({progress:e.filename,bytes,total:e.bytes}));last=now;}cb(null,chunk);}});
  await pipeline(Readable.fromWeb(response.body),check,createWriteStream(partial,{flags:'wx'}));
  if(bytes!==e.bytes||sha.digest('hex')!==e.sha256)throw Error('Official input size/SHA256 mismatch; partial retained');
  try{await link(partial,dest);}catch(error){if(!['EPERM','ENOTSUP','EXDEV'].includes(error.code))throw error;await copyFile(partial,dest,constants.COPYFILE_EXCL);}await unlink(partial);console.log(JSON.stringify({downloaded:e.filename,bytes,elapsedMs:performance.now()-started,sha256:e.sha256}));
 }
 console.log(JSON.stringify({verified:true,profile,files:records.length,actualDownloadedBytes:needed}));
}
