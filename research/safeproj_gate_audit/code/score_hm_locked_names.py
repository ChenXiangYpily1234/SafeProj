"""Interpret audit-only names literally. The scoring loop, model and inputs stay fixed."""
from common import *
checkref()
base=D/'stage_c/locks';file=D/'code/hm_eval.py';raw=file.read_text()
fixed=read(D/'stage_c/continuous/hm_controls/registered.json')['files']
assert digest(file)==fixed[rel(file)]
assert len(sys.argv)==2 and Path(sys.argv[1]).resolve()==(base/'step_hm.json').resolve()
ref=read(base/'step_hm.json')
assert len(ref)==1
for name,row in ref.items():
 assert name.startswith('Step_') and name.endswith('_3') and Path(row['adapter']).name=='epoch3'
 assert digest(Path(row['adapter'])/'adapter_model.safetensors')==row['sha256']
k="for seed in SEEDS:\n for method in methods:\n  name=f'{method}_{seed}'"
assert raw.count(k)==1
new=raw.replace(k,"for _ in [None]:\n for name in sorted(info):")
print('HM schedule correction, fixed evaluator',digest(file),'adapted name iteration',sha(new.encode()),'jobs',list(ref),flush=True)
exec(compile(new,str(file),'exec'),dict(__name__='__main__',__file__=str(file)))
for name in ref:
 for t in range(int(os.environ['LOCAL_RANK']),8,int(os.environ['WORLD_SIZE'])):
  b=D/'stage_c/hm_eval'/name
  item=read(b/f'check_{t}.json')
  assert item['checkpoint_sha256']==ref[name]['sha256']
  assert all(digest(b/f'{sp}_{t}.jsonl')==item[sp]['output_sha256'] for sp in ('dev','test','unseen'))
