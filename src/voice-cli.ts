import { execFile } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { copyFile, mkdir, open, readFile, unlink, writeFile } from 'node:fs/promises';
import { constants } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, resolve } from 'node:path';
import { promisify } from 'node:util';
import { validateSpeechInput, type Request } from './request.js';
import { VoiceLibrary } from './voices.js';
import { exportVoiceReference } from './voice-export.js';
import { wavHeader } from './wav.js';
import type { PlaybackSource, WasapiPlayer } from './wasapi.js';

type Flags = Map<string, string>;

export function libraryPath(flags: Flags) {
  return resolve(flags.get('--library') ?? process.env.SOVITSKIT_VOICES_DIR ??
    resolve(process.env.LOCALAPPDATA || homedir(), 'SovitsKit', 'voices'));
}

export async function manageVoices(action: string, args: string[], flags: Flags) {
  const root = libraryPath(flags);
  const lib = new VoiceLibrary(root);
  const [name = '', label = ''] = args;
  const options: Record<string,string[]> = {
    list: [], show: [], remove: [], add: ['--config','--prepare-config'],
    'add-emotion': ['--ref','--audio','--text','--language','--prepare-config'],
    'remove-emotion': [],
  };
  if (!Object.hasOwn(options,action)) throw new Error('Unknown voices action. Run sovitskit --help');
  for (const k of flags.keys()) {
    if (k !== '--library' && !options[action]!.includes(k)) throw new Error('Unexpected option for voices '+action+': '+k);
  }
  const count = action === 'list' ? 0 : action.endsWith('-emotion') ? 2 : 1;
  if (args.length !== count) throw new Error('Usage: voices '+action+['',' NAME',' NAME LABEL'][count]);
  if (action === 'list') return {library:root, voices:await lib.list()};
  if (action === 'remove') {
    await lib.remove(name);
    return {removed:name, assetsPreserved:true};
  }
  if (action === 'add') {
    const path = flags.get('--config');
    if (!path) throw new Error('voices add requires --config FILE');
    await lib.add(name,path,flags.get('--prepare-config'));
  }
  if (action === 'remove-emotion') await lib.removeEmotion(name,label);
  if (action === 'add-emotion') {
    let ref = flags.get('--ref');
    if (ref) {
      if (['--audio','--text','--prepare-config','--language'].some(key => flags.has(key))) throw new Error('Use either --ref or --audio with --text');
    } else {
      const config = await lib.get(name);
      const prepare = flags.get('--prepare-config') ?? config.prepareConfig;
      const audio = flags.get('--audio'), text = flags.get('--text');
      if (!audio || !text || !prepare) throw new Error('Provide --ref DIR or --audio WAV --text TRANSCRIPT and a registered or explicit --prepare-config FILE');
      if (config.acceleration !== 'ggml-ov-native') throw new Error('Emotions require ggml-ov-native');
      if (Object.hasOwn(config.emotionReferences ?? {},label)) throw new Error('Emotion already registered');
      if (!label.trim() || label.trim() !== label || /[\\/]/.test(label)) throw new Error('Invalid emotion label');
      ref = resolve(root,name,'reference-'+randomUUID());
      await exportVoiceReference(prepare,audio,text,flags.get('--language') ?? 'zh',ref);
    }
    await lib.setEmotion(name,label,ref);
  }
  const c = await lib.get(name);
  return {name,library:root,device:c.device,acceleration:c.acceleration ?? 'none',
    ggmlDevice:c.ggmlDevice,emotions:Object.keys(c.emotionReferences ?? {}),canExport:Boolean(c.prepareConfig)};
}

export async function synthesisRequest(flags: Flags): Promise<Request> {
  const path = flags.get('--request');
  if (path) {
    for (const opt of ['--text','--emotion','--pause-ms','--language','--seed','--top-k','--top-p','--temperature']) {
      if (flags.has(opt)) throw new Error('Set '+opt+' inside --request JSON instead');
    }
    const json = JSON.parse((await readFile(path,'utf8')).replace(/^\uFEFF/,''));
    const fields = ['text','emotion','pauseMs','segments','language','seed','topK','topP','temperature','streaming'];
    if (!json || typeof json !== 'object' || Array.isArray(json) || Object.keys(json).some(k=>!fields.includes(k))) {
      throw new Error('Expected an SDK request object. Select the voice with --voice');
    }
    if (json.language !== undefined && typeof json.language !== 'string') throw new Error('Invalid language');
    if (json.streaming !== undefined && typeof json.streaming !== 'boolean') throw new Error('Invalid streaming flag');
    if (json.streaming === false && flags.has('--server')) throw new Error('--server requires streaming');
    const streaming = flags.has('--stream') || (json.streaming ?? true);
    validateSpeechInput(json);
    return {...json, streaming};
  }
  const text = flags.get('--text');
  if (!text?.trim()) throw new Error('Supply --text TEXT or --request FILE');
  const request:Request = { text, language: flags.get('--language') ?? 'zh', streaming: flags.has('--stream'),
    seed: Number(flags.get('--seed') ?? 9001), topK: Number(flags.get('--top-k') ?? 5),
    topP: Number(flags.get('--top-p') ?? 0.8), temperature: Number(flags.get('--temperature') ?? 0.7) };
  if (flags.has('--emotion')) request.emotion=flags.get('--emotion');
  if (flags.has('--pause-ms')) request.pauseMs=Number(flags.get('--pause-ms'));
  validateSpeechInput(request);
  return request;
}

async function requestSpeech(address:string, voice:string|undefined, request:Request, signal?:AbortSignal) {
  const url = new URL(address);
  if (url.protocol !== 'http:' || !['localhost','127.0.0.1','[::1]'].includes(url.hostname) ||
      url.username || url.password || url.pathname !== '/' || url.search || url.hash) {
    throw new Error('--server requires an HTTP loopback origin such as http://127.0.0.1:9879');
  }
  const { streaming, topK, topP, ...fields } = request;
  const response = await fetch(new URL('/v1/audio/speech',url),{
    method:'POST', redirect:'error', signal, headers:{'content-type':'application/json'},
    body:JSON.stringify({...fields,voice,top_k:topK,top_p:topP}),
  });
  if (!response.ok) throw new Error('Synthesis failed (HTTP '+response.status+'). Check the voice, emotion and service status.');
  if (response.headers.get('content-type') !== 'audio/pcm' || response.headers.get('x-tts-channels') !== '1' ||
      response.headers.get('x-tts-sample-format') !== 's16le') throw new Error('Expected mono S16LE PCM from SovitsKit');
  const rate=Number(response.headers.get('x-tts-sample-rate'));
  if (!Number.isInteger(rate) || rate < 8000 || rate > 192000 || !response.body) throw new Error('Invalid PCM response');
  return {url, response, rate};
}

export async function renderViaServer(address:string, voice:string|undefined, request:Request, out:string) {
  const {response, rate} = await requestSpeech(address,voice,request);
  const pcm=Buffer.from(await response.arrayBuffer());
  await mkdir(dirname(resolve(out)),{recursive:true});
  await writeFile(out,Buffer.concat([wavHeader(pcm.length,rate),pcm]),{flag:'wx'});
  return {voice,output:resolve(out),sampleRate:rate,audioSeconds:pcm.length/(2*rate)};
}

export async function serverPlayback(address:string, voice:string|undefined, request:Request, signal:AbortSignal): Promise<PlaybackSource> {
  const {url, response, rate} = await requestSpeech(address, voice, request, signal);
  const token = response.headers.get('x-sovitskit-playback-id');
  const reader = response.body!.getReader();
  let ended = false;
  return {
    async *[Symbol.asyncIterator]() {
      let tail = Buffer.alloc(0);
      try {
        for (;;) {
          const item = await reader.read();
          if (item.done) break;
          // HTTP packet boundaries can split a signed 16-bit sample.
          const pcm = Buffer.concat([tail, item.value]);
          const end = pcm.length - pcm.length % 2;
          tail = pcm.subarray(end);
          if (end) yield {sampleRate:rate, pcm:pcm.subarray(0,end)};
        }
        if (tail.length) throw new Error('Truncated PCM sample');
      } finally {
        ended = true;
        reader.releaseLock();
      }
    },
    async reportBufferedMs(ms) {
      if (!token || ended) return;
      const ack = await fetch(new URL('/v1/audio/playback',url), {
        method:'POST', redirect:'error', signal:AbortSignal.any([signal,AbortSignal.timeout(2000)]),
        headers:{'content-type':'application/json'},
        body:JSON.stringify({playback_id:token, buffered_ms:ms}),
      });
      // The server can finish generating while the device still drains.
      if (!ack.ok && ack.status !== 409) throw new Error('Playback feedback failed (HTTP '+ack.status+')');
    },
  };
}

/** Optionally save the original PCM while playing, without buffering a whole WAV in memory. */
export async function playLive(player: WasapiPlayer, source: PlaybackSource, signal:AbortSignal, out?:string) {
  if (!out) return player.play(source, {signal});
  const dest = resolve(out), partial = dest+'.part';
  await mkdir(dirname(dest), {recursive:true});
  const file = await open(partial,'wx');
  try {
    await file.writeFile(Buffer.alloc(44));
    const result = await player.play({
      reportBufferedMs: ms => source.reportBufferedMs?.(ms),
      async *[Symbol.asyncIterator]() {
        for await (const chunk of source) {
          await file.writeFile(chunk.pcm);
          yield chunk;
        }
      },
    }, {signal});
    await file.write(wavHeader(result.playedFrames*2,result.sampleRate),0,44,0);
    await file.close();
    await copyFile(partial,dest,constants.COPYFILE_EXCL);
    return result;
  } finally {
    await file.close();
    await unlink(partial);
  }
}

export async function playWav(path:string) {
  const script = "$ErrorActionPreference='Stop'; $p=[System.Media.SoundPlayer]::new($env:SOVITSKIT_PREVIEW_WAV); try{$p.Load(); $p.PlaySync()}finally{$p.Dispose()}";
  const powershell=resolve(process.env.SystemRoot!, 'System32/WindowsPowerShell/v1.0/powershell.exe');
  await promisify(execFile)(powershell,['-NoProfile','-NonInteractive','-Command',script],
    {windowsHide:true,env:{...process.env,SOVITSKIT_PREVIEW_WAV:resolve(path)}});
}
