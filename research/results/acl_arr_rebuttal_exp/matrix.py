from pathlib import Path
import json
A=Path(__file__).parent;R=Path('results');E=R/'acl_supplement_e01_e11';N=A/'part1_noise_stress';U=A/'unseen';U.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
def matrix(ds,route):
 hm=ds=='HM';op=route=='OP';d={}
 if hm:
  root=R/'hm_3epoch_3seed_testseen' if op else R/'paper_final_polish/part1_hm_directkd_8row'
  t=read(root/('frozen_hm_3seed_dev_thresholds.json' if op else 'frozen_dev_thresholds.json'))
  if not op:t.update({k:v for k,v in read(E/'hm/frozen.json').items() if k.startswith('Hard')})
  for k,v in t.items():
   if k.endswith(('avg','ensemble')):continue
   f=root/'blind'/k if op else (E/'hm' if k.startswith('Hard') else R/'hm_direct_iv3_supplements' if k.startswith(('Raw','SAIP')) else root)/k/'test'
   d[k]=dict(v,path=str(f))
 else:
  base=R/'evade_reviewer_supplements';l=R/'evade_lora_final_supplements'
  root=base/'task1_fp32_reeval' if op else l/'part2_direct_kd_8row'
  t=read(root/('frozen_dev_thresholds.json' if op else 'all_thresholds.json'))
  if not op:t.update({k:v for k,v in read(E/'evade/all_thresholds.json').items() if 'Hard' in k})
  for k,v in t.items():
   if k.endswith(('avg','ensemble')):continue
   f=root if op else l/'part1_direct_refs' if k in ('Teacher','E20') else base/'task2_offpolicy' if k.startswith(('M_OffKD_Raw','M_OffKD_SAIP')) else E/'evade' if 'Hard' in k else root
   d[k.removeprefix('M_OffKD_')]=dict(v,path=str(f/k))
 return d,t
if __name__=='__main__':
 for ds in ['HM','EVADE']:
  for route in ['OP','KD']:
   d,t=matrix(ds,route)
   print(ds,route,list(d),[k for k in d if not Path(d[k]['path']).is_dir()])
