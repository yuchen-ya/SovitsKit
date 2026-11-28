// MIT. One resident Session, zero queued synthesis requests.
import { createServer, type ServerResponse, type IncomingMessage } from 'node:http';
import { randomUUID } from 'node:crypto';
import type { Session, Request, Metrics } from './index.js';
import type { SynthesisStream } from './pcm-stream.js';

function json(response: ServerResponse, status: number, value: unknown) {
  if (!response.destroyed) response.writeHead(status, {'content-type':'application/json; charset=utf-8','cache-control':'no-store'}).end(JSON.stringify(value));
}
async function body(request: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[]=[];let bytes=0;
  for await(const chunk of request) {
    bytes+=chunk.length;
    if(bytes>65536) throw new Error('Request body exceeds 64 KiB');
    chunks.push(chunk);
  }
  const value=JSON.parse(Buffer.concat(chunks).toString('utf8'));
  if(!value || typeof value!=='object' || Array.isArray(value)) throw new Error('Expected a JSON object');
  return value;
}
async function write(response: ServerResponse, pcm: Buffer) {
  if(response.destroyed) throw new Error('Client disconnected');
  if(response.write(pcm)) return;
  await new Promise<void>((resolve,reject)=>{
    const clean=()=>{response.off('drain',drain);response.off('close',close);response.off('error',error);};
    const drain=()=>{clean();resolve();},close=()=>{clean();reject(new Error('Client disconnected'));},error=(e:Error)=>{clean();reject(e);};
    response.once('drain',drain);response.once('close',close);response.once('error',error);
  });
}
function speech(value:Record<string,unknown>): Request {
  if(value.model!==undefined && value.model!=='default') throw new Error('Only the configured default model is loaded');
  if(value.voice!==undefined && value.voice!=='default') throw new Error('Only the configured default voice is loaded');
  if(value.response_format!==undefined && value.response_format!=='pcm') throw new Error('response_format must be pcm (mono S16LE)');
  if(value.stream===false) throw new Error('This endpoint requires streaming PCM');
  if(value.speed!==undefined && value.speed!==1) throw new Error('speed must be 1');
  const text=value.input??value.text;
  if(typeof text!=='string') throw new Error('input or text must be a string');
  const generation=value.generation;
  if(generation!==undefined && (!generation || typeof generation!=='object'||Array.isArray(generation))) throw new Error('generation must be an object');
  const params=(generation??value) as Record<string,unknown>;
  const request:Request={text,streaming:true};
  if(value.language!==undefined) {if(typeof value.language!=='string') throw new Error('language must be a string');request.language=value.language;}
  for(const [wire,key] of [['seed','seed'],['top_k','topK'],['top_p','topP'],['temperature','temperature']] as const) {
    if(params[wire]!==undefined) {if(typeof params[wire]!=='number') throw new Error(wire+' must be a number');request[key]=params[wire] as number;}
  }
  return request;
}

/** The caller owns Session lifecycle. close() stops HTTP and cancels its active request. */
export async function createLocalServer(session: Session, options: {host?:string;port?:number}={}) {
  const host=options.host??'127.0.0.1',port=options.port??9879;
  if(!['127.0.0.1','::1','localhost'].includes(host)) throw new Error('Local service must bind to loopback');
  if(!Number.isInteger(port)||port<0||port>65535) throw new Error('Invalid port');
  let active:{id:string;stream:SynthesisStream}|undefined,last:Metrics|undefined,closing=false;
  const server=createServer((request,response)=>{
    void (async()=>{
      const port=request.socket.localPort;
      const hosts=['127.0.0.1','localhost','[::1]'].map(name=>port===80?name:`${name}:${port}`);
      const authority=request.headers.host?.toLowerCase();
      const origin=request.headers.origin;
      if(!authority || !hosts.includes(authority) || (origin!==undefined && origin!==`http://${authority}`)) {
        json(response,403,{error:'Local requests only'});return;
      }
      const path=request.url?.split('?')[0];
      if(request.method==='GET' && path==='/health') {
        const info=session.runtimeInfo;
        const status=closing?'closing':session.status;
        json(response,status==='ready'?200:503,{status,busy:!!active,requestId:active?.id??null,model:'default',queueCapacity:0,
          backend:{runtime:'python',device:info.device,g2pwDevice:info.g2pwDevice??null,bertDevice:info.bertDevice??null,accelerationRequested:info.accelerationRequested,trtModules:info.trtModules??[],torchModules:info.torchModules??[],
            lastAccelerationUsed:last?.accelerationUsed??null,lastFallbackReason:last?.fallbackReason?'Backend fallback':null}});return;
      }
      if(request.method==='POST' && path==='/v1/audio/cancel') {
        const value=await body(request);
        if(typeof value.request_id!=='string') throw new Error('request_id is required');
        const current=active;
        const cancelled=current?.id===value.request_id ? await session.cancel() : false;
        json(response,200,{request_id:value.request_id,cancelled});return;
      }
      if(request.method!=='POST'||path!=='/v1/audio/speech') {json(response,404,{error:'Not found'});return;}
      if(closing) {json(response,503,{error:'Service closing'});return;}
      if(active) {json(response,409,{error:'Model busy; no requests are queued'});return;}
      const value=await body(request),input=speech(value);
      const id=value.request_id??randomUUID();
      if(typeof id!=='string'||! /^[A-Za-z0-9_.:-]{1,128}$/.test(id)) throw new Error('Invalid request_id');
      if(closing || session.status!=='ready') {json(response,503,{error:'Runtime unavailable'});return;}
      if(active) {json(response,409,{error:'Model busy; no requests are queued'});return;}
      const stream=session.synthesizeStream(input);active={id,stream};
      const disconnected=()=>{if(!response.writableEnded && active?.stream===stream) void session.cancel();};
      response.once('close',disconnected);
      try {
        for await(const chunk of stream) {
          if(!response.headersSent) response.writeHead(200,{'content-type':'audio/pcm','cache-control':'no-store','x-request-id':id,
            'x-tts-request-id':String(chunk.requestId),'x-tts-sample-rate':String(chunk.sampleRate),'x-tts-sample-format':chunk.format,'x-tts-channels':String(chunk.channels)});
          await write(response,chunk.pcm);
        }
        last=await stream.completed;
        response.end();
      } catch(error) {
        const cancelled=(error as Error).name==='AbortError';
        if(!response.headersSent) json(response,cancelled?409:500,{error:cancelled?'Request cancelled':'Synthesis failed',request_id:id});
        else response.destroy();
      } finally {response.off('close',disconnected);if(active?.stream===stream) active=undefined;}
    })().catch(()=>{if(!response.headersSent) json(response,400,{error:'Invalid request'});else response.destroy();});
  });
  server.headersTimeout=10000;server.requestTimeout=30000;server.keepAliveTimeout=5000;
  await new Promise<void>((resolve,reject)=>{server.once('error',reject);server.listen(port,host==='localhost'?'127.0.0.1':host,()=>{server.off('error',reject);resolve();});});
  const address=server.address();if(!address||typeof address==='string') throw new Error('Missing server address');
  let closed:Promise<void>|undefined;
  return {server,url:`http://${host==='::1'?'[::1]':host}:${address.port}`,
    close() {
      if(closed) return closed;closing=true;
      closed=(async()=>{
        const stopped=new Promise<void>((resolve,reject)=>server.close(e=>e?reject(e):resolve()));
        if(active) {await session.cancel();await active?.stream.return?.().catch(()=>{});}
        server.closeAllConnections();await stopped;
      })();return closed;
    }};
}
