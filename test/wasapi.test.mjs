import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {createServer} from 'node:http';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {WasapiPlayer} from '../dist/index.js';
import {playLive, serverPlayback} from '../dist/voice-cli.js';

test('streaming HTTP playback feeds back before EOF, rejoins split samples and saves the original PCM',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'sovitskit-wasapi-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const file=join(dir,'speech.wav');
  const first=Buffer.from([1,2,3]);
  const feedback=[];
  let speech;
  const server=createServer(async(req,res)=>{
    let raw='';
    for await(const chunk of req) raw+=chunk;
    if(req.url==='/v1/audio/playback'){
      feedback.push(JSON.parse(raw));
      res.writeHead(204).end();
      speech.end(Buffer.from([4,5,6]));
      return;
    }
    speech=res;
    res.writeHead(200,{'content-type':'audio/pcm','x-tts-channels':'1','x-tts-sample-format':'s16le',
      'x-tts-sample-rate':'32000','x-sovitskit-playback-id':'fresh'});
    res.write(first);
  });
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  t.after(()=>{server.close();server.closeAllConnections();});
  const signal=AbortSignal.timeout(5000);
  const source=await serverPlayback('http://127.0.0.1:'+server.address().port,'default',{text:'hello'},signal);
  const sink={async play(stream){
    let frames=0;
    for await(const {pcm} of stream){
      assert.equal(pcm.length%2,0);
      frames+=pcm.length/2;
      if(frames===1) await stream.reportBufferedMs(125);
    }
    return {sampleRate:32000,playedFrames:frames};
  }};
  await playLive(sink,source,signal,file);
  assert.deepEqual(feedback,[{playback_id:'fresh',buffered_ms:125}]);
  const wav=await readFile(file);
  assert.equal(wav.readUInt32LE(40),6);
  assert.deepEqual(wav.subarray(44),Buffer.from([1,2,3,4,5,6]));
});

test('unavailable output releases a synthesis iterator and reports the launch failure',async()=>{
  let returned=false;
  const player=new WasapiPlayer({python:join(tmpdir(),'missing-sovitskit-output-python.exe')});
  const source={
    [Symbol.asyncIterator]() {return this;},
    next(){throw new Error('should wait for output initialization');},
    async return(){returned=true;return {done:true};},
  };
  try {
    await assert.rejects(player.play(source),/start WASAPI player Python/);
    assert.ok(returned);
  } finally {await player.close();}
});
