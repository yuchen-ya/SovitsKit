"""MIT. Summarize opt-in nested wall spans; not GPU kernel timing."""
import json,sys
from collections import defaultdict
from pathlib import Path

trace,benchmark,output=map(Path,sys.argv[1:4])
rows=[json.loads(line)for line in trace.read_text(encoding='utf8').splitlines()if line.strip()]
bench=json.loads(benchmark.read_text(encoding='utf8'))
started={};spans=[]
for row in rows:
 if row['event']=='start':started[row['spanId']]=row
 elif row['event']=='end':
  begin=started.pop(row['spanId']);spans.append({**begin,**row,'beginMs':begin['atMs'],'providers':begin.get('providers')})
if started:raise RuntimeError('Unfinished trace spans; request may still be running')
children=defaultdict(float)
for span in spans:
 if span.get('parentSpanId')is not None:children[span['parentSpanId']]+=span['durationMs']
groups=defaultdict(lambda:defaultdict(list))
for span in spans:
 span['exclusiveTimedWallMs']=max(0,span['durationMs']-children[span['spanId']])
 groups[str(span.get('requestId','startup'))][span['name']].append(span)
summary={}
for request,names in groups.items():
 summary[request]=sorted([dict(name=name,calls=len(values),inclusiveWallMs=sum(v['durationMs']for v in values),maxWallMs=max(v['durationMs']for v in values),exclusiveTimedWallMs=sum(v['exclusiveTimedWallMs']for v in values),providers=next((v['providers']for v in values if v['providers']),None))for name,values in names.items()],key=lambda r:-r['inclusiveWallMs'])
points={row['name']:row['atMs']for row in rows if row['event']=='point' and row['name'].endswith(('.start','.end'))and row['name']!='request.start'}
milestones={name.removesuffix('.start'):points[name.removesuffix('.start')+'.end']-at for name,at in points.items()if name.endswith('.start')and name.removesuffix('.start')+'.end'in points}
result=dict(note='Inclusive parent/child wall times overlap. Exclusive timed wall is not GPU time. Client metrics retain startup and complete request boundaries.',milestonesMs=milestones,components=summary,startupMs=bench['startupMs'],client=bench['results'])
with output.open('x',encoding='utf8')as file:json.dump(result,file,indent=2)
print(json.dumps(dict(startupMs=result['startupMs'],client=[dict(first=r['requestToFirstPcmMs'],total=r['totalMs'],processToPcm=r['processStartToFirstPcmMs'])for r in bench['results']],largest={k:v[:5]for k,v in summary.items()})))
