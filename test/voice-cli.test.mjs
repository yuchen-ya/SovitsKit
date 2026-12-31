import test from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

async function fixture(t) {
  const dir=await mkdtemp(join(tmpdir(),'sovitskit-cli-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const env={...process.env,SOVITSKIT_VOICES_DIR:join(dir,'声音')};
  const cli=async (...args)=>JSON.parse((await promisify(execFile)(process.execPath,['dist/cli.js',...args],{env,windowsHide:true})).stdout);
  return {dir,cli};
}

test('CLI registers a voice, binds and drops a label, and preserves input assets on removal',async t=>{
  const {dir,cli}=await fixture(t);
  const config=join(dir,'voice-source.json'), ref=join(dir,'feature.npz');
  const json=JSON.stringify({schemaVersion:1,backend:'python',device:'igpu',acceleration:'ggml-ov-native',
    python:'python.exe',stateDir:'state',threads:4,timeoutMs:1000,ggmlGptDirectory:'gpt',
    ovSovitsDirectory:'sovits',ovFrontendDirectory:'frontend',referenceNativePath:'default'});
  await writeFile(config,json);
  await writeFile(ref,'fixture');
  await cli('voices','add','小雨','--config',config);
  assert.deepEqual((await cli('voices','list')).voices,['小雨']);
  await cli('voices','add-emotion','小雨','开心','--ref',ref);
  assert.deepEqual((await cli('voices','show','小雨')).emotions,['开心']);
  await assert.rejects(cli('synth','--voice','小雨','--emotion','错误','--text','测试','--out',join(dir,'x.wav')),/configured emotion/);
  assert.deepEqual((await cli('voices','remove-emotion','小雨','开心')).emotions,[]);
  await cli('voices','remove','小雨');
  assert.deepEqual((await cli('voices','list')).voices,[]);
  assert.equal(await readFile(ref,'utf8'),'fixture');
  assert.equal(await readFile(config,'utf8'),json);
});

test('CLI renders named preview and segmented requests over loopback without playback or overwrites', async t=>{
  const {dir,cli}=await fixture(t);
  const requests=[];
  const server=createServer(async (req,res)=>{
    let raw='';
    req.setEncoding('utf8');
    for await (const data of req) raw+=data;
    requests.push(JSON.parse(raw));
    res.writeHead(200,{'content-type':'audio/pcm','x-tts-sample-rate':'32000','x-tts-channels':'1','x-tts-sample-format':'s16le'});
    res.end(Buffer.from([1,0,2,0]));
  });
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  t.after(()=>server.close());
  const host='http://127.0.0.1:'+server.address().port;
  const out=join(dir,'试听.wav'),file=join(dir,'request.json');
  await cli('voices','preview','小雨','--server',host,'--emotion','反问','--pause-ms','0','--text','你好？','--out',out);
  assert.equal(requests[0].voice,'小雨');
  assert.equal(requests[0].emotion,'反问');
  assert.equal(requests[0].pauseMs,0);
  const wav=await readFile(out);
  assert.equal(wav.readUInt32LE(24),32000);
  assert.deepEqual(wav.subarray(44),Buffer.from([1,0,2,0]));
  const segments=[{text:'第一段。',pauseMs:500},{text:'第二段。',emotion:'开心'}];
  await writeFile(file,JSON.stringify({seed:541,topK:7,segments}));
  const render=(address,path)=>cli('synth','--voice','小雨','--server',address,'--request',file,'--out',path);
  await render(host,join(dir,'正常.wav'));
  assert.deepEqual(requests[1],{voice:'小雨',seed:541,top_k:7,segments});
  await assert.rejects(render('https://example.invalid',out),/loopback/);
  await assert.rejects(render(host,out),/EEXIST|already exists/);
  assert.deepEqual(await readFile(out),wav);
});
