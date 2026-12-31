from gpu import *
dist.init_process_group('nccl',device_id=dev)
assert dist.get_world_size()==8
rr=rows('train')
prompt=direct();pr.verify_tokens(prompt)
def train(k,seed,smoke):
 folder=B/f'{k}_{seed}';folder.mkdir(exist_ok=True)
 dest=folder/('smoke' if smoke else 'train')
 dest.mkdir(exist_ok=True)
 if (dest/'summary.json').exists():return
 if not smoke:assert read(folder/'smoke/summary.json')['updates']==2
 path=Path('results')/['evade_competitors_full58_seed42/noisy_or','evade_competitors_full58_seed42/r2guard','evade_competitors_seed42/evade_decomp','evade_stable_controls_seed42/raw_overall'][off.index(k)]/'rule_cache.json'
 cache=read(path)
 assert cache['train_sha256']==read(data/'manifest.json')['splits']['train']['sha256'] and cache['temperature']==4
 assert set(cache['logits'])=={r['id'] for r in rr}
 torch.manual_seed(seed);m=adapt(model()).train()
 params=[p for p in m.parameters() if p.requires_grad]
 assert all('lora_' in n and 'language_model' in n for n,p in m.named_parameters() if p.requires_grad)
 for p in params:dist.broadcast(p.data,0)
 torch.manual_seed(seed+rank);opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.01)
 order=list(rr);random.Random(seed).shuffle(order)
 for old in ['Raw','SAIP']:
  ref=read(Path('results/evade_reviewer_supplements/task2_offpolicy')/f'M_OffKD_{old}_{seed}/train/summary.json');assert ref['order']==hashlib.sha256(json.dumps([r['id'] for r in order]).encode()).hexdigest() and ref['prompt']==prompt
 dist.barrier();start=time.monotonic();spike=pos=neg=0
 for step,i in enumerate(range(0,len(order),128),1):
  batch=order[i:i+128];local=batch[rank::8]
  opt.zero_grad(set_to_none=True)
  lr=5e-5*(step/6 if step<=6 else .5*(1+math.cos(math.pi*(step-7)/52)))
  opt.param_groups[0]['lr']=lr
  z=verdict(m,[pr.image(r) for r in local],[prompt]*len(local))
  t=z.new_tensor([cache['logits'][r['id']] for r in local]).div(1 if cache.get('target_logits_are_final_at_temperature') else 4)
  if k.endswith('Veto'):t=t+((58-step)/57)*z.detach()
  t=t.sigmoid()
  loss=F.binary_cross_entropy_with_logits(z,t,reduction='sum')/len(batch)
  assert torch.isfinite(loss)
  loss.backward()
  grad=torch.cat([p.grad.flatten() for p in params]);dist.all_reduce(grad)
  for p,g in zip(params,grad.split([p.numel() for p in params])):p.grad=g.view_as(p)
  norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
  p=z.detach().sigmoid()
  x=torch.stack([loss.detach(),(p>.99).sum()/len(batch),(p<.01).sum()/len(batch),z.detach().sum()/len(batch)])
  dist.all_reduce(x);l,h,low,mean=x.tolist()
  spike=spike+1 if norm>100 else 0;pos=pos+1 if h>.95 else 0;neg=neg+1 if low>.95 else 0
  if not rank:
   with (dest/'log.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,lr=lr,loss=l,norm=norm,mean_z=mean,high=h,low=low))+'\n')
  assert norm>0 and spike<3 and max(pos,neg)<5
  opt.step()
  if step==2 and smoke:break
 torch.cuda.synchronize();dist.barrier();seconds=time.monotonic()-start
 if not rank:
  if not smoke:
   m.save_pretrained(dest,safe_serialization=True,save_embedding_layers=False)
   with safe_open(dest/'adapter_model.safetensors',framework='pt') as f:assert len(f.keys())==len(params) and all(n.endswith(('lora_A.weight','lora_B.weight')) for n in f.keys())
  save(dest/'summary.json',dict(seed=seed,updates=step,gpu_h=seconds*8/3600,cache=str(path),batch=128,rollouts=0,lr=5e-5,warmup=6,T=4,order=hashlib.sha256(json.dumps([r['id'] for r in order]).encode()).hexdigest(),prompt=prompt))
  print(k,seed,step,seconds,flush=True)
 dist.barrier()
jobs={}
for seed in seeds:
 for k in off:
  for smoke in [True,False]:
   train(k,seed,smoke);gc.collect();torch.cuda.empty_cache()
  jobs[f'{k}_{seed}']=str(B/f'{k}_{seed}'/'train')
if not rank:save(B/'inventory.json',dict(available=jobs))
dist.destroy_process_group()
