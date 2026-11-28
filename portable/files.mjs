// MIT. Exclusive, link-free local imports and relative SHA256 inventories.
import {createReadStream,constants} from 'node:fs';
import {lstat,readdir,mkdir,copyFile,writeFile,readFile} from 'node:fs/promises';
import {resolve,relative,isAbsolute,dirname,join} from 'node:path';
import {createHash} from 'node:crypto';

export function inside(root,path) {
  const rel=relative(resolve(root),resolve(root,path));
  if(!rel||rel==='..'||rel.startsWith('..\\')||rel.startsWith('../')||isAbsolute(rel)) throw Error('Path must stay inside its root: '+path);
  return resolve(root,path);
}
export async function hash(path) {
  const digest=createHash('sha256');for await(const chunk of createReadStream(path))digest.update(chunk);return digest.digest('hex');
}
export async function files(root,select=()=>true,prefix='') {
  const result=[];
  for(const entry of await readdir(join(root,prefix),{withFileTypes:true})) {
    const name=join(prefix,entry.name).replaceAll('\\','/');
    if(!select(name,entry.isDirectory()))continue;
    if(entry.isSymbolicLink())throw Error('Links are not imported: '+name);
    if(entry.isDirectory())result.push(...await files(root,select,name));
    else if(entry.isFile())result.push(name);else throw Error('Unsupported file: '+name);
  }
  return result.sort();
}
export async function copy(source,destination,component,entries,relativeRoot) {
  const stat=await lstat(source);if(!stat.isFile()||stat.isSymbolicLink())throw Error('Expected a regular file: '+source);
  await mkdir(dirname(destination),{recursive:true});
  await copyFile(source,destination,constants.COPYFILE_EXCL);
  const sha256=await hash(source);if(sha256!==await hash(destination))throw Error('Import changed while copying: '+destination);
  entries.push({path:relative(relativeRoot,destination).replaceAll('\\','/'),bytes:stat.size,sha256,component});
}
export async function json(path,value){await writeFile(path,JSON.stringify(value,null,2)+'\n',{flag:'wx'});}
export async function verify(root,manifest,{exact=false}={}) {
  if(!Array.isArray(manifest.files)||!manifest.files.length)throw Error('Empty file inventory');
  const seen=new Set();let bytes=0;
  for(const file of manifest.files) {
    if(isAbsolute(file.path))throw Error('Inventory paths must be relative');
    const path=inside(root,file.path);
    if(file.path.includes('\\')||seen.has(file.path))throw Error('Invalid or duplicate inventory path');seen.add(file.path);
    let parent=dirname(path);while(parent!==resolve(root)){if((await lstat(parent)).isSymbolicLink())throw Error('Inventory traverses a link');parent=dirname(parent);}
    const stat=await lstat(path);
    if(!stat.isFile()||stat.isSymbolicLink()||stat.size!==file.bytes||await hash(path)!==file.sha256)throw Error('File validation failed: '+file.path);
    bytes+=stat.size;
  }
  if(manifest.bytes!==undefined&&manifest.bytes!==bytes)throw Error('Inventory byte count changed');
  if(exact)for(const path of await files(root))if(!seen.has(path))throw Error('Unlisted file: '+path);
  return {verified:true,files:seen.size,bytes};
}
export async function readJson(path){return JSON.parse((await readFile(path,'utf8')).replace(/^\uFEFF/,''));}
