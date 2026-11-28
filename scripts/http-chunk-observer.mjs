// MIT. Diagnostic HTTP transfer framing only; a transfer chunk is not a word span.
export function observeHttpChunks(request,clock){
  const result={chunks:[],chunked:null};
  request.once('socket',socket=>{
    let buffer=Buffer.alloc(0),stage='headers',remaining=0,size=0,first;
    const observe=data=>{
      if(stage==='done')return;buffer=Buffer.concat([buffer,data]);
      for(;;){
        if(stage==='headers'){
          const i=buffer.indexOf('\r\n\r\n');if(i<0)return;
          result.chunked=/transfer-encoding:\s*chunked/i.test(buffer.subarray(0,i).toString('latin1'));buffer=buffer.subarray(i+4);
          if(!result.chunked){stage='done';return;}stage='size';
        }
        if(stage==='size'){
          const i=buffer.indexOf('\r\n');if(i<0)return;size=parseInt(buffer.subarray(0,i).toString('ascii').split(';')[0],16);buffer=buffer.subarray(i+2);
          if(!Number.isSafeInteger(size)||size<0){result.error='Invalid chunk size';stage='done';return;}
          if(size===0){stage='done';return;}remaining=size;first=undefined;stage='body';
        }
        if(stage==='body'){
          if(!buffer.length)return;if(first===undefined)first=clock();const n=Math.min(remaining,buffer.length);remaining-=n;buffer=buffer.subarray(n);
          if(remaining)return;result.chunks.push({bytes:size,firstByteAtMs:first,completeAtMs:clock()});stage='crlf';
        }
        if(stage==='crlf'){if(buffer.length<2)return;buffer=buffer.subarray(2);stage='size';}
      }
    };
    socket.prependListener('data',observe);
    const remove=()=>socket.removeListener('data',observe);
    request.once('response',response=>{response.once('end',remove);response.once('close',remove)});request.once('error',remove);
  });
  return result;
}
