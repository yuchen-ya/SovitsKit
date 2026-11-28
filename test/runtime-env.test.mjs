// Process-launch policy tests; no Python, GPU or neural inference.
import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { resolve } from 'node:path';
import { Session } from '../dist/index.js';

function launchEnvironment(device, overrides={}) {
  const oldSpawn=childProcess.spawn,previous={};let captured;
  for(const key of ['CUDA_CACHE_PATH','CUDA_CACHE_DISABLE','CUDA_CACHE_MAXSIZE','PYTHONPATH','PYTHONHOME','PYTHONNOUSERSITE']) {previous[key]=process.env[key];delete process.env[key];}
  Object.assign(process.env,overrides);
  const child=new EventEmitter();child.stdin=new PassThrough();child.stdout=new PassThrough();child.stderr=new PassThrough();
  childProcess.spawn=(_exe,_args,options)=>{captured=options.env;return child;};syncBuiltinESMExports();
  try {new Session({device,stateDir:resolve('state'),source:process.cwd(),python:'unused',threads:4});return captured;}
  finally {
    childProcess.spawn=oldSpawn;syncBuiltinESMExports();
    for(const [key,value]of Object.entries(previous)) {if(value===undefined)delete process.env[key];else process.env[key]=value;}
    child.stdout.end();child.stderr.end();child.stdin.end();child.emit('close',0,null);
  }
}
test('CUDA launch scopes default driver disk cache without changing compilation or precision policy',()=>{
  const env=launchEnvironment('cuda');assert.equal(env.CUDA_CACHE_PATH,resolve('state/cache/cuda-driver'));
  assert.equal(env.CUDA_CACHE_DISABLE,undefined);assert.equal(env.CUDA_CACHE_MAXSIZE,undefined);
  assert.equal(env.CUDA_FORCE_PTX_JIT,process.env.CUDA_FORCE_PTX_JIT);
  assert.equal(env.NVIDIA_TF32_OVERRIDE,process.env.NVIDIA_TF32_OVERRIDE);
});
test('explicit driver cache path, size and disabled-cache policy are preserved',()=>{
  const explicit={CUDA_CACHE_PATH:resolve('explicit-cache'),CUDA_CACHE_DISABLE:'1',CUDA_CACHE_MAXSIZE:'536870912'};
  const env=launchEnvironment('cuda',explicit);for(const [key,value]of Object.entries(explicit))assert.equal(env[key],value);
});
test('CPU launch does not select a CUDA cache and continues hiding GPUs',()=>{
  const env=launchEnvironment('cpu');assert.equal(env.CUDA_CACHE_PATH,undefined);assert.equal(env.CUDA_VISIBLE_DEVICES,'');
});

test('runtime launch ignores foreign Python homes, search paths and user site-packages',()=>{
 const env=launchEnvironment('cpu',{PYTHONPATH:resolve('foreign-site'),PYTHONHOME:resolve('foreign-python'),PYTHONNOUSERSITE:'0'});
 assert.equal(env.PYTHONPATH,undefined);assert.equal(env.PYTHONHOME,undefined);assert.equal(env.PYTHONNOUSERSITE,'1');assert.equal(env.HF_HUB_OFFLINE,'1');assert.equal(env.TRANSFORMERS_OFFLINE,'1');
});
test('worker does not inherit application credentials or proxy URLs',()=>{
  const env=launchEnvironment('cpu',{HF_TOKEN:'secret-sentinel',APP_API_KEY:'secret-sentinel',HTTPS_PROXY:'proxy-sentinel'});
  for(const key of ['HF_TOKEN','APP_API_KEY','HTTPS_PROXY'])assert.equal(env[key],undefined);
});
