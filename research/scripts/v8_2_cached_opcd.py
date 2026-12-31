import argparse,json,random,hashlib,sys
from pathlib import Path
import numpy as np,torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
sys.path.insert(0,'training/evade_pc_opcd'); from protocol import Protocol,dataset
from peft import LoraConfig,get_peft_model
from safeproj_prox_core import compute_proximal_gates,compute_online_student_gate,compute_kl_trust_weight
TARGETS=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
ROOT=Path('artifacts/codex_goal_v8_2'); C=Path('artifacts/codex_goal_v6/caches')
def inject(base):
 t=[n for n,m in base.named_modules() if n.startswith('model.language_model.') and n.rsplit('.',1)[-1] in TARGETS and isinstance(m,torch.nn.Linear)]
 model=get_peft_model(base,LoraConfig(r=64,lora_alpha=128,lora_dropout=.05,bias='none',target_modules=t,task_type='CAUSAL_LM'))
 model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 return model,{n:v for n,v in model.named_parameters() if v.requires_grad}
def loadcache():
 return {r['item_id']:r for r in map(json.loads,open(C/'evade_qwen3vl_train.jsonl'))} if (C/'evade_qwen3vl_train.jsonl').exists() else {r['item_id']:r for r in map(json.loads,open(C/'evade_qwen3vl_8b_train.jsonl'))}
def devcache():
 f=C/'evade_qwen3vl_dev.jsonl'; f=f if f.exists() else C/'evade_qwen3vl_8b_dev_seen.jsonl'; return [r for r in map(json.loads,open(f))]
def eval_split(p,student,rows,out):
 student.eval(); zs=[]
 with torch.inference_mode():
  for st in range(0,len(rows),12):
   bb=rows[st:st+12]; ims=[p.image(r) for r in bb]; ev=p.generate(student,p.evidence_batch(ims),limit=64); texts=[p.answer_text(x[1]) for x in ev]; z=p.decision(student,p.encode(ims,texts)).double().diff(dim=-1).flatten().cpu().numpy(); zs.extend(z.tolist())
 y=np.asarray([r['label'] for r in rows]); z=np.asarray(zs); prob=expit(z); np.savez(out,item_id=np.asarray([r['id'] for r in rows]),y_true=y,logit=z,prob=prob); return {'brier':float(np.mean((prob-y)**2)),'auroc':float(roc_auc_score(y,prob))}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['OPCD-Baseline','Static-SAIP-Full','Safe-RC-OPD']);ap.add_argument('--seed',type=int,default=42);args=ap.parse_args(); random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.backends.cuda.matmul.allow_tf32=False
 p=Protocol();splits=dataset()[1]; cache=loadcache(); devc=devcache(); ydev=np.asarray([r['label'] for r in devc]); q0d=expit(np.asarray([r['z_overall'] for r in devc])/4); q1d=expit(np.asarray([max(r['z_rules']) for r in devc])/4); rho0=compute_proximal_gates(ydev,q0d,q1d)['rho_prox']
 rows=[r for r in splits['train'] if r['id'] in cache]; student,params=inject(p.model('2B')); student.train(); opt=torch.optim.AdamW(params.values(),lr=5e-5,weight_decay=.01); log=[]; rho=float(rho0); outbase=ROOT/'preds/opcd'; outbase.mkdir(parents=True,exist_ok=True)
 for step in range(58):
  b=rows[(step*2)%len(rows):(step*2)%len(rows)+2]; ims=[p.image(r) for r in b]; ev=p.generate(student,p.evidence_batch(ims),limit=64); texts=[p.answer_text(x[1]) for x in ev]; scores=p.decision(student,p.encode(ims,texts)).float().diff(dim=-1).flatten(); ts=[]; ws=[]
  for r in b:
   rr=cache[r['id']]; q0=float(expit(rr['z_overall']/4)); q1=float(expit(max(rr['z_rules'])/4));
   if args.arm=='OPCD-Baseline': rt=0.; w=1.
   elif args.arm=='Static-SAIP-Full': rt=1.; w=1.
   else: rt=rho; w=float(compute_kl_trust_weight(torch.tensor(q0+rt*(q1-q0)),torch.tensor(q0)))
   ts.append(q0+rt*(q1-q0));ws.append(w)
  target=torch.tensor(ts,device='cuda',dtype=torch.float32).clamp(1e-4,1-1e-4); loss=torch.nn.functional.binary_cross_entropy_with_logits(scores,target,weight=torch.tensor(ws,device='cuda')); opt.zero_grad(); loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(params.values(),1.0));opt.step();
  rec={'seed':args.seed,'step':step+1,'loss':float(loss.detach()),'grad_norm':gn,'rho_t':rho,'mean_w_trust_all':float(np.mean(ws)),'mean_w_trust_conflict':float(np.mean([w for w,r in zip(ws,b) if abs(float(expit(cache[r['id']]['z_overall']/4))-float(expit(max(cache[r['id']]['z_rules'])/4)))>.1])) if any(abs(float(expit(cache[r['id']]['z_overall']/4))-float(expit(max(cache[r['id']]['z_rules'])/4)))>.1 for r in b) else 1.0}
  if args.arm=='Safe-RC-OPD' and (step+1)%10==0:
   m=eval_split(p,student,splits['dev_seen'],outbase/f'_tmp_{args.seed}_dev.npz'); d=np.load(outbase/f'_tmp_{args.seed}_dev.npz'); gate=compute_online_student_gate(ydev,d['prob'],q0d,q1d); rho=float(gate['rho_t']); rec.update({'dev_brier':m['brier'],'dev_auroc':m['auroc'],'gamma_s_raw':float(np.mean((ydev-d['prob'])*(q1d-q0d))/ (np.mean((q1d-q0d)**2)+1e-8)),'gamma_s_deb':gate['gamma_s_deb'],'rho_t_prox':gate['rho_t_prox']})
  log.append(rec); print(json.dumps(rec),flush=True)
 folder=ROOT/f'checkpoints/opcd/{args.arm}_seed{args.seed}';folder.mkdir(parents=True,exist_ok=True);student.save_pretrained(folder);(ROOT/'logs').mkdir(exist_ok=True);(ROOT/'logs'/f'opcd_{args.arm}_{args.seed}.json').write_text(json.dumps(log,indent=2))
 for split in ['dev_seen','test_seen']:
  eval_split(p,student,splits[split],outbase/f'{args.arm}_seed{args.seed}_{split}.npz')
if __name__=='__main__':main()
