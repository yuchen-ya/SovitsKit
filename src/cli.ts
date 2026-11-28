#!/usr/bin/env node
import { writeFile, access } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import {pythonEnvironment} from './config.js';
import { Session, createLocalServer, init, doctor, loadConfig, fingerprint, type Request } from './index.js';

const help = `SovitsKit (Windows x64)
  init                          create ignored local config; never overwrite
  doctor [--config file]         check configured local assets (no model load)
  prepare-trt-speaker --out PLAN --config file  export/validate a private speaker engine
  prepare-trt-gpt --out DIRECTORY --config file  export/validate unified dual-profile FP16 GPT engine
  prepare-trt-sovits --out DIRECTORY --config file  export/validate acoustic encoder & fused flow-decoder engines
  serve [--host 127.0.0.1] [--port 9879] [--config file]
  synth --text TEXT --out WAV [--stream] [--config file]
  bench --text TEXT --out PREFIX [--runs 3] [--stream] [--config file]
Options: --seed 9001 --top-k 5 --top-p 0.8 --temperature 0.7 --language zh
bench: one fresh process and repeated requests in the same process; writes JSON + WAV.
No model downloads or GPU auto-selection. TensorRT modules depend on the selected acceleration mode.`;
function privateRuntimeError(error: unknown): never {
  if (process.env.SOVITSKIT_WORKER_STDERR==='1') throw error;
  throw new Error('Inference failed. Run doctor to check assets, or enable SOVITSKIT_WORKER_STDERR=1 for private diagnostics.');
}
async function main() {
  const args = process.argv.slice(2); const command = args.shift(); const flags = new Map<string, string>();
  for (let i = 0; i < args.length; i++) { const k = args[i]!; if (!k.startsWith('--')) throw new Error(`Unexpected argument ${k}`); if (k === '--stream' || k==='--check-cancel') flags.set(k, 'true'); else { const v = args[++i]; if (!v || v.startsWith('--')) throw new Error(`Value required for ${k}`); flags.set(k, v); } }
  const allowed = ['--config','--text','--out','--stream','--runs','--seed','--top-k','--top-p','--temperature','--language','--check-cancel','--host','--port']; for(const k of flags.keys()) if(!allowed.includes(k)) throw new Error(`Unknown option ${k}`);
  if (!command || command === 'help' || command === '--help') { console.log(help); return; }
  if (command === 'init') { console.log(await init(process.cwd())); return; }
  if (!['doctor','serve','synth','bench','prepare-trt-speaker','prepare-trt-gpt','prepare-trt-sovits'].includes(command)) throw new Error(`Unknown command ${command}`);
  const c = await loadConfig(flags.get('--config') ?? 'sovitskit.local.json');
  if(command.startsWith('prepare-trt-')) {
    if(c.device !== 'cuda' || !flags.get('--out')) throw new Error(`${command} requires device=cuda and --out`);
    const missing=(await doctor({...c,acceleration:'none'})).filter(p=>!p.exists);
    if(missing.length) throw new Error(`Missing runtime assets: ${missing.map(p=>p.name).join(', ')}; run doctor before engine preparation.`);
    const helper=fileURLToPath(new URL(command==='prepare-trt-gpt'?'../python/prepare_trt_ar.py':command==='prepare-trt-sovits'?'../python/prepare_trt_sovits.py':'../python/prepare_trt_speaker.py',import.meta.url));
    const child=spawn(c.python,['-B','-u',helper,resolve(flags.get('--out')!)],{cwd:c.source,windowsHide:true,env:pythonEnvironment({PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8',PYTHONDONTWRITEBYTECODE:'1'})});
    child.stdout.pipe(process.stdout); child.stderr.pipe(process.stderr); child.stdin.on('error',()=>{}); child.stdin.end(JSON.stringify(c)+'\n');
    const code=await new Promise<number|null>((resolve,reject)=>{child.once('error',reject);child.once('close',resolve)});
    if(code!==0) throw new Error(`TRT preparation failed (${code}); inspect stderr; no unvalidated engine should be used`);
    return;
  }
  if (command === 'doctor') { const checks = await doctor(c); const bertDevice = c.bertDevice ?? c.device; console.log(JSON.stringify({ platform: process.platform, node: process.version, backend: c.backend, device: c.device, acceleration: c.acceleration ?? 'none', g2pwDevice: c.g2pwDevice ?? 'cpu', bertDevice, bertCpuDtype: bertDevice === 'cpu' ? (c.bertCpuDtype ?? 'bf16') : null, checks }, null, 2)); if(checks.some(p => !p.exists)) process.exitCode = 1; return; }
  if (process.platform !== 'win32') throw new Error('SovitsKit requires Windows');
  if(command==='serve') {
    const host=flags.get('--host')??'127.0.0.1',port=Number(flags.get('--port')??9879);
    if(!['127.0.0.1','::1','localhost'].includes(host)) throw new Error('Local service must bind to loopback');
    if(!Number.isInteger(port)||port<0||port>65535) throw new Error('Invalid port');
    const session=await Session.start(c).catch(privateRuntimeError);
    try {
      const service=await createLocalServer(session,{host,port});
      console.log(JSON.stringify({url:service.url,model:'default',stream:'POST /v1/audio/speech',cancel:'POST /v1/audio/cancel',queueCapacity:0}));
      await new Promise<void>((resolve,reject)=>{
        let stopping=false;
        const stop=()=>{if(stopping)return;stopping=true;void service.close().then(resolve,reject);};
        process.once('SIGINT',stop);process.once('SIGTERM',stop);
        service.server.once('close',()=>{process.off('SIGINT',stop);process.off('SIGTERM',stop);resolve();});
      });
    } finally {await session.close();}
    return;
  }
  const text = flags.get('--text'); const out = flags.get('--out'); if(!text || !out) throw new Error('--text and --out are required');
  const request: Request = { text, language: flags.get('--language') ?? 'zh', streaming: flags.has('--stream'), seed: Number(flags.get('--seed') ?? 9001), topK: Number(flags.get('--top-k') ?? 5), topP: Number(flags.get('--top-p') ?? 0.8), temperature: Number(flags.get('--temperature') ?? 0.7) };
  if(request.streaming && c.acceleration === 'cuda-graph') throw new Error('CUDA Graph is non-stream only; select acceleration=none for --stream');
  const runs = command === 'bench' ? Number(flags.get('--runs') ?? 3) : 1; if(!Number.isInteger(runs) || runs < 1 || runs > 201) throw new Error('--runs must be 1..201');
  const start = performance.now(); const session = await (command==='synth' ? Session.start(c).catch(privateRuntimeError) : Session.start(c)); const startupMs = performance.now() - start;
  try {
    if(command==='synth') {
      const m=await session.synthesize(request,out).catch(privateRuntimeError);
      const {device,packages,accelerationRequested,trtModules,torchModules}=session.runtimeInfo;
      const {chunks,pcmBytes,sampleRate,audioSeconds,requestToFirstPcmMs,totalMs,accelerationUsed}=m;
      console.log(JSON.stringify({schemaVersion:1,startupMs,runtime:{device,packages,accelerationRequested,trtModules,torchModules},
        results:[{chunks,pcmBytes,sampleRate,audioSeconds,requestToFirstPcmMs,totalMs,accelerationUsed,
          fallbackReason:m.fallbackReason?'Backend fallback':null,processStartToFirstPcmMs:startupMs+requestToFirstPcmMs}]},null,2));
      return;
    }
    await writeFile(`${out}.start.json`,JSON.stringify({runtime:session.runtimeInfo},null,2)+'\n',{flag:'wx'});
    const results = [];
    for(let i=0; i<runs; i++) { const path = `${out}.${i}.wav`; const metrics = await session.synthesize(request, path); results.push({ run: i, state: i === 0 ? 'fresh-process-first-request' : 'same-process-warm-request', output: resolve(path), ...metrics, processStartToFirstPcmMs: i === 0 ? startupMs + metrics.requestToFirstPcmMs : null }); }
    let cancellation;
    if(flags.has('--check-cancel')) {
      const cancelledPath=`${out}.cancel.wav`;
      const pending=session.synthesize(request,cancelledPath).then(()=>({rejected:false,message:null}),e=>({rejected:true,message:String(e.message)}));
      await new Promise(r=>setTimeout(r,50)); const t=performance.now(); const acknowledged=await session.cancel();
      cancellation={requestedAfterMs:50,acknowledged,requestCancelAckMs:performance.now()-t,...await pending,outputExists:await access(cancelledPath).then(()=>true,()=>false),partialExists:await access(`${cancelledPath}.part`).then(()=>true,()=>false),recovery:await session.synthesize(request,`${out}.recovery.wav`)};
    }
    const report = { schemaVersion: 1, recordedAt: new Date().toISOString(), startupMs, runtime: session.runtimeInfo, provenance: await fingerprint(c), request, results, cancellation, memoryNote: 'Torch allocator metrics only; not total device/process VRAM. Use external sampled nvidia-smi/NVML for peak process VRAM and idle delta.' };
    await writeFile(`${out}.json`, JSON.stringify(report, null, 2) + '\n', { flag:'wx' });
    console.log(JSON.stringify(report, null, 2));
  } finally { await session.close(); }
}
main().catch(e => { console.error(`SovitsKit: ${e instanceof Error ? e.message : e}`); process.exitCode = 1; });
