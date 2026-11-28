// Complete queries are appended immediately; terminating a persistent nvidia-smi can lose buffered CSV rows.
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { appendFile, access } from 'node:fs/promises';
const exec = promisify(execFile);
const [file, stop] = process.argv.slice(2);
if(!file || !stop) throw new Error('Expected CSV path and stop-sentinel path');
for(;;) {
  try { await access(stop); break; } catch {}
  const start = performance.now();
  const { stdout } = await exec('nvidia-smi', ['--id=0','--query-gpu=timestamp,index,memory.used,utilization.gpu','--format=csv,noheader,nounits'], { windowsHide:true, timeout:5000 });
  await appendFile(file, stdout);
  await new Promise(r=>setTimeout(r,Math.max(0,100-(performance.now()-start))));
}
