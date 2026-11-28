// MIT. Whole-device driver samples; not kernel occupancy.
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {access,appendFile} from 'node:fs/promises';
const exec=promisify(execFile),[file,stop]=process.argv.slice(2);
for(;;){
  try{await access(stop);break;}catch{}
  const start=performance.now();
  const {stdout}=await exec('nvidia-smi',['--id=0','--query-gpu=memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],{windowsHide:true,timeout:5000});
  const v=stdout.trim().split(',').map(x=>{const n=Number(x.trim());return Number.isFinite(n)?n:null});
  await appendFile(file,JSON.stringify({timeMs:Date.now(),totalMiB:v[0],memoryMiB:v[1],gpuUtilizationPercent:v[2],temperatureC:v[3],powerW:v[4]})+'\n');
  await new Promise(r=>setTimeout(r,Math.max(0,100-(performance.now()-start))));
}
