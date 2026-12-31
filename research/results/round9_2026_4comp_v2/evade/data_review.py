from pathlib import Path
import os,json,hashlib
S=Path(__file__).resolve().parent
D=Path('results/evade_8row_test2000_seed42')
A=S/'task1_fp32_reeval';B=S/'task2_offpolicy';C=S/'task4_fp32_dev_cache'
data=Path('../datasets/evade-bench')
read=lambda p:json.loads(p.read_text())
lines=lambda p:list(map(json.loads,p.open()))
def save(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False,ensure_ascii=False));tmp.replace(p)
def rows(split):
 name={'dev':'dev_seen','train':'train','test':'test_seen'}[split]
 p=data/(name+'.json')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==read(data/'manifest.json')['splits'][name]['sha256']
 v=read(p);assert len(v)==len(set(r['id'] for r in v))==dict(dev=500,test=2000,train=7332)[split]
 return v
seeds=[41,42,43]
names=['Vanilla','C02_NoisyOR_FKL_w03','C03_R2Guard_FKL_w03','C04_EVADEDecomp_FKL_w03','C01_Veto_ACL2026','F02']
off=['M_OffKD_Raw','M_OffKD_SAIP']
def inventory():
 v={'Teacher':None,'E20':None}
 for n in names:
  for seed in seeds:
   p=D/'multiseed'/f'seed{seed}'/'models'/n/'A' if seed!=42 else {'Vanilla':Path('results/evade_stable_controls_seed42/vanilla'),'F02':Path('results/evade_fkl_factorial_seed42/F02/A')}.get(n,D/n/'A')
   v[f'{n}_{seed}']=str(p)
 return v
if __name__=='__main__':
 for p in (A,B,C):p.mkdir(exist_ok=True)
 v=inventory();missing={k:p for k,p in v.items() if p and not all((Path(p)/f).is_file() for f in ['adapter_model.safetensors','adapter_config.json'])}
 save(A/'inventory.json',dict(available={k:p for k,p in v.items() if k not in missing},missing=missing));print(missing)
