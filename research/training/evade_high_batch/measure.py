from pathlib import Path
from time import sleep,time,monotonic
import json,subprocess,csv,sys,statistics
q=Path(sys.argv[1]); tag=sys.argv[2]
run=q/f'smoke_A_{tag}'
rank0=run/'rank0.jsonl'
deadline=monotonic()+900
while not rank0.exists() and monotonic()<deadline:
 sleep(.25)
if not rank0.exists():
 sys.exit("No timed smoke rows")
pid=int((q/'smoke.pid').read_text())
values={}
peak_device_memory=0
with (q/f'smoke_gpu_{tag}.csv').open('w',buffering=1) as f:
 w=csv.writer(f)
 w.writerow(('unix','gpu','util_gpu','memory_mib','power_w'))
 while Path(f'/proc/{pid}/cmdline').exists():
  rows=[line for line in rank0.read_text().splitlines() if line]
  if len(rows)>=2: break
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True)
  for row in csv.reader(raw.splitlines(),skipinitialspace=True):
   w.writerow((time(),*row))
   values.setdefault(row[0],[]).append(int(row[1]))
   peak_device_memory=max(peak_device_memory,int(row[2]))
  sleep(.45)
def result(rank):
 p=run/f'rank{rank}.jsonl'
 if not p.exists(): return []
 return [json.loads(l) for l in p.read_text().splitlines() if l]
data=[result(rank) for rank in range(8)]
batch=json.loads((run/"train_config.json").read_text())["global_batch"]
valid=all(len(r)==2 and r[-1]["prompts"]==2*batch for r in data)
means={k:statistics.mean(v) for k,v in values.items()}
overall=statistics.mean(means.values()) if means else None
c=json.loads((run/"train_config.json").read_text())
total_rollouts=sum(4*r["local_prompts"] for rank in data for r in rank)
usable_complete_rate=(sum(r.get("usable_completed",0) for rank in data for r in rank)/total_rollouts
                      if total_rollouts and c.get("verl_python") else None)
summary=dict(valid_steps=valid,mean_utilization_pct=overall,per_gpu_mean_pct=means,
             samples_per_gpu={k:len(v) for k,v in values.items()},
             peak_allocated_mib=max((r[-1]['allocated_peak_mib'] for r in data if r),default=None),
             peak_device_memory_mib=peak_device_memory or None,
             passed=bool(valid and overall is not None and overall>=90
                         and (usable_complete_rate is None or usable_complete_rate>=.9)),
             global_batch=batch,fast_probes=c.get("fast_probes",False),two_level_probes=c.get("two_level_probes",False),
             verl_python=c.get("verl_python"),
             usable_completed_rate=usable_complete_rate,
             throughput_prompts_per_s=2*batch/data[0][-1]["elapsed_seconds"] if valid else None)
(q/f'smoke_measurement_{tag}.json').write_text(json.dumps(summary,indent=2)+"\n")
