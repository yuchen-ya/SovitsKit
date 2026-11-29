// MIT. Assemble the npm allowlist into a NEW code-only portable directory.
import {execFileSync} from 'node:child_process';
import {mkdir,readFile} from 'node:fs/promises';
import {resolve,dirname,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {copy,json,inside} from '../portable/files.mjs';
const root=resolve(dirname(fileURLToPath(import.meta.url)),'..'),out=resolve(process.argv[2]??'');
if(!process.argv[2])throw Error('Usage: node scripts/build-portable.mjs NEW_DIRECTORY');
const npm=process.env.npm_execpath??join(dirname(process.execPath),'node_modules/npm/bin/npm-cli.js');
const pack=JSON.parse(execFileSync(process.execPath,[npm,'pack','--dry-run','--json','--ignore-scripts','--cache',join(root,'.sovitskit/cache/npm-audit')],{cwd:root,encoding:'utf8',windowsHide:true}))[0];
const paths=pack.files.map(f=>f.path);
// Defense independent of package.json: never import private state through an expanded allowlist.
for(const path of paths){
  inside(root,path);
  if(!/^(?:dist\/[^/]+\.(?:js|d\.ts)|python\/[^/]+\.py|patches\/gpt-sovits-e91506f1\.patch|portable\/[^/]+\.(?:mjs|cmd)|licenses\/[^/]+\.txt|requirements\/(?:[^/]+\.txt|README\.md|(?:cpu|gpu)-inputs\.sources\.json)|scripts\/(?:prepare-runtime\.ps1|apply-upstream-patch\.py|service-windows\.ps1|(?:stage|verify)-runtime\.mjs|fetch-inputs\.mjs)|native\/ggml_gpt\/(?:build\.ps1|sovitskit_ggml_gpt\.(?:cpp|h)|third_party\/ggml\/(?:[^/]+\.h|LICENSE))|docs\/(?:benchmark|interfaces|engine-compatibility|portable-runtime|reference-features|developer-setup|models|releases\/0\.(?:[123]\.0|3\.1))\.md|README\.md|LICENSE|THIRD_PARTY_NOTICES\.md|package\.json)$/.test(path))throw Error('Unexpected package file: '+path);
  if(/\b[A-Z]:[\\/]|\\Users\\|miniconda3/i.test(await readFile(join(root,path),'utf8')))throw Error('Machine/private path in package: '+path);
}
await mkdir(dirname(out),{recursive:true});await mkdir(out);const entries=[];
for(const path of paths)await copy(join(root,path),join(out,path),path==='python/minimal_t2s.py'?'Apache-2.0-derived':'SovitsKit-code-and-notices',entries,out);
await json(join(out,'bundle-components.json'),{
  schemaVersion:1,kind:'code-only-local-artifact',version:pack.version,publication:false,
  components:[
    {name:'SovitsKit original code',license:'MIT',notice:'LICENSE'},
    {name:'minimal_t2s.py derived transformer',license:'Apache-2.0',source:'https://github.com/GPT-SoVITS-Devel/GPT-SoVITS_minimal_inference',revision:'6916eb2e9c227aeb28468ce6fa86ad5b17ead532',notice:'licenses/GPT-SoVITS-minimal-Apache-2.0.txt'},
    {name:'GPT-SoVITS inference source',bundled:false,license:'MIT',source:'https://github.com/RVC-Boss/GPT-SoVITS',revision:'e91506f1fba265e1841617c3042a1573206a7351',handling:'explicit private local import; checkpoints and dictionaries have separate terms'},
    {name:'Node.js >=22 / CPython / native and Python dependencies / NVIDIA components',bundled:false,handling:'explicit local import only; incomplete binary provenance/redistribution review'},
    {name:'models / reference audio / TensorRT plans / caches / local configuration',bundled:false,handling:'private local assets; never part of the code archive'}
  ],requirements:{platform:'win32',architecture:'x64',node:'>=22',runtime:'user-prepared Python for SDK; staged manifest only for optional portable import; no automatic installation'},
  sourceManifest:'core-files.sha256.json',thirdPartyNotices:'THIRD_PARTY_NOTICES.md'
});
const {hash}=await import('../portable/files.mjs');const content=await readFile(join(out,'bundle-components.json'));
entries.push({path:'bundle-components.json',bytes:content.length,sha256:await hash(join(out,'bundle-components.json')),component:'bundle-component-metadata'});
await json(join(out,'core-files.sha256.json'),{schemaVersion:1,status:'code-only artifact; no runtime/model redistribution approval',files:entries,bytes:entries.reduce((a,f)=>a+f.bytes,0)});
console.log(JSON.stringify({created:true,files:entries.length+1,bytes:entries.reduce((a,f)=>a+f.bytes,0),nativeBinaries:0,models:0}));
