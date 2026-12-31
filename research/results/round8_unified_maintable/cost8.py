from pathlib import Path
import csv,os,json
assert os.environ['CUDA_VISIBLE_DEVICES']==''
R=Path(__file__).parent
rows=[]
def add(k,s):
 assert s>=0
 rows.append(dict(stage=k,seconds=s,cards=8,GPU_h=s/450))
def times(k):return list(map(float,(R/k).read_text().split()))
for a,b in zip(times('start'),times('trainend'),strict=True):add('Math train + Dev + checkpoint',b-a)
starts={}
for line in (R/'times').read_text().splitlines():
 k,s,t=line.split()
 if s=='start':starts[k]=float(t)
 else:add(k+' '+s,float(t)-starts.pop(k))
assert not starts
add('Teacher512 failed through final log', (R/'teacher.log').stat().st_mtime-times('teacherstart')[0])
add('Teacher512 PB',times('teacherend')[0]-times('restart_teacher')[0])
add('Total allocated wall',sum(v['seconds'] for v in rows))
with open(R/'cost.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
