"""MIT. Export whole-card resource traces and compact statistics, without GPU use."""
import json,sys,os
from pathlib import Path
root=Path(sys.argv[1]);report=json.loads((root/'report.json').read_text(encoding='utf8'))
os.environ.setdefault('MPLCONFIGDIR',str(root/'plot-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
rows=[json.loads(line)for line in(root/'gpu.jsonl').read_text().splitlines()]
t0=rows[0]['timeMs'];times=np.array([(r['timeMs']-t0)/1000 for r in rows])
fig,axes=plt.subplots(4,1,figsize=(12,9),sharex=True,layout='constrained')
fields=[('gpuUtilizationPercent','Whole-card GPU utilization (%)'),('memoryMiB','Device memory (MiB)'),('temperatureC','Temperature (C)'),('powerW','Board power (W)')]
colors={'A':'#3b82f6','B':'#22c55e','C':'#f97316'}
for ax,(key,label) in zip(axes,fields):
 ax.plot(times,[r[key] if r[key] is not None else np.nan for r in rows],lw=.8,color='#334155')
 ax.set_ylabel(label);ax.grid(alpha=.2)
 for name,case in report['cases'].items():ax.axvspan((case['beginMs']-t0)/1000,(case['endMs']-t0)/1000,color=colors[name],alpha=.15,label=name)
 if key=='memoryMiB':ax.axhline(rows[0]['totalMiB'],color='#dc2626',ls='--',lw=.8,label='Device capacity')
axes[0].legend(loc='upper right',ncol=3,title='A: TTS; B: resident idle; C: concurrent')
axes[0].set_title('RTX 5080: actual driver samples, not kernel occupancy')
axes[-1].set_xlabel('Seconds since first resource sample')
fig.savefig(root/'resources.png',dpi=160);plt.close(fig)
def quant(v):return dict(n=len(v),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),min=float(min(v)),max=float(max(v)))
summary=dict(cases={k:dict(tts=v['summary'],resources=v['resources'])for k,v in report['cases'].items()},sampleIntervalMs=report['resourceSampling']['actualMedianIntervalMs'],initial=report['initialResources'],final=report['finalResources'],motionStartupMs=report['motionLoadWallMs'])
summary['fullRunPeakMiB']=max(r['memoryMiB']for r in rows)
summary['nominalHeadroomAtSampledPeakMiB']=rows[0]['totalMiB']-summary['fullRunPeakMiB']
summary['motionStandaloneMs']=quant([r['endMs']-r['startMs']for r in report['motionOnly']])
for trigger in ['encode','generation']:
 values=[r for r in report['cases']['C']['samples']if r['trigger']==trigger]
 summary['C_'+trigger]=dict(ttsFirstMs=quant([r['metrics']['requestToFirstPcmMs']for r in values]),ttsTotalMs=quant([r['metrics']['totalMs']for r in values]),motionWallMs=quant([r['motion']['endMs']-r['motion']['startMs']for r in values]),encoderMs=quant([r['motion']['value']['metrics']['encode_s']*1000 for r in values]),generationMs=quant([r['motion']['value']['metrics']['generation_s']*1000 for r in values]))
summary['actualOverlapSamples']=report['cases']['C']['actualOverlapSamples']
summary['motionFramesFinite']=all(r['motion']['rawFinite']for r in report['cases']['C']['samples'])
summary['uncachedMotionPrompts']=sum(not r['motion']['value']['metrics']['cache_hit']for r in report['cases']['C']['samples'])
(root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print(json.dumps(summary))
