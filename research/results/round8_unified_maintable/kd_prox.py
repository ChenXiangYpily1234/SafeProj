import sys
sys.path.insert(0,'results/math_track_c_final_closure/code')
from lora import *
from shared import *
import packed,six
def init():
 global rank,t,dev
 rank=six.setup()
 torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_tf32=False
 torch.set_float32_matmul_precision('highest')
 assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision()=='highest'
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=datetime.timedelta(minutes=30))
 t=ev.tokenizer(ev.S);assert endpoint(t)==endpoint(ev.tokenizer(ev.T))
 dev=[tokseq(ev,t,r) for r in load('dev')]
@torch.inference_mode()
def evaluate(model,folder):
 # Dev shard aggregation is performed offline by scripts/finalize_pb_continuous_dev.py.
 # Skipping the in-training barrier avoids a known NCCL hang after the last
 # checkpoint while leaving all adapters and training logs intact.
 return
 model.eval();barrier();start=time.time();pred=[]
 for shard in range(rank,8,8):
    sub=dev[shard::8];pred=[]
    for j in range(0,len(sub),8):pred.extend(ev.score(model,t,sub[j:j+8]).tolist())
    unique(folder/f'score{shard}.f32',np.array(pred,'f').tobytes())
 barrier()

def score_accumulate(ev, model, tokenizer, seqs, ys):
 # Keep only one long-sequence autograd graph live at a time. The original
 # packed eight-way call retained all graphs until backward and exceeded the
 # 80 GB L20Y limit for the Qwen3 8B student.
 zs=[]
 for s,y in zip(seqs, ys, strict=True):
  z=packed.score(ev,model,tokenizer,[s],chunk=1)[0]
  (F.binary_cross_entropy_with_logits(z,y,reduction='sum')/64).backward()
  zs.append(z.detach())
 return torch.stack(zs)
 if not rank:
    z=np.empty(500,'f')
    for i in range(8):z[i::8]=np.fromfile(folder/f'score{i}.f32','f')
    unique(folder/'dev.f32',z.tobytes())
    save(folder/'dev.json',dict(**qa(z),sha=sha(folder/'dev.f32'),elapsed=time.time()-start,evaluator=sha(L)))
 barrier()
def reference():
 for key,path in zip(REF,[ev.T,ev.S]):
    barrier();ts=time.time();m=ev.model(path)
    evaluate(m,loc(key))
    del m;gc.collect();torch.cuda.empty_cache();barrier()
    if not rank:save(loc(key)/'cost.json',dict(wall=time.time()-ts))
def run(m,params,method,seed,init_state,trial):
 name=variant('KD_'+method,seed);folder=loc(name)/('smoke' if trial else 'full')
 base=m.get_base_model()
 with torch.no_grad():
    for p,q in zip(params,init_state,strict=True):p.copy_(q)
 torch.manual_seed(seed+rank);random.seed(seed)
 opt=torch.optim.AdamW(params,lr=LR,weight_decay=.01)
 sched=build_scheduler(opt,248);win=deque(maxlen=5);spikes=0
 barrier();start=time.time();logs=[];forward=0;why=None
 for step,idx in enumerate(batches(seed),1):
    tick=time.time();m.train();opt.zero_grad(set_to_none=True)
    ix=six.split(idx,train,rank);seq=[train[i] for i in ix]
    if sum(map(len,seq))>5500:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    elif base.is_gradient_checkpointing:base.gradient_checkpointing_disable()
    y=targets[ix,DIRECT.index(method)]
    z=score_accumulate(ev,base,t,seq,y)
    assert z.dtype==torch.float32
    if method.endswith("VetoRaw"):y=torch.sigmoid(y/3+(1-(step-1)/247)*z.detach())
    loss=F.binary_cross_entropy_with_logits(z,y,reduction='sum')/64
    norm=reduce_gradients(params)
    with torch.no_grad():
        p=z.sigmoid()
        st=torch.stack([loss.detach()*64,p.sum(),(p>.99).sum(),(p<.01).sum(),((p*(1-p))<.001).sum(),((4*z).round()==4*z).sum()]).double()
        dist.all_reduce(st);v,prob,hi,lo,sat,grid=(st/64).tolist()
    spikes=spikes+1 if norm>100 else 0;win.append(1 if hi>.95 else -1 if lo>.95 else 0)
    if not all(math.isfinite(r) for r in [v,norm,prob]):why='nonfinite'
    elif spikes>=3:why='gradient_spikes'
    elif abs(sum(win))==5:why='unidirectional_collapse'
    lr=opt.param_groups[0]['lr']
    if not why:opt.step();sched.step()
    torch.cuda.synchronize()
    r=dict(step=step,seed=seed,method=method,batch_sha256=sig(idx),loss=v if math.isfinite(v) else None,gradient_norm=norm if math.isfinite(norm) else None,p=prob if math.isfinite(prob) else None,high=hi,low=lo,saturation=sat,grid=grid,lr=lr,guard=why,seconds=time.time()-tick)
    logs.append(r)
    if not rank:
        folder.mkdir(exist_ok=True,parents=True)
        with (folder/'log.jsonl').open('a') as fp:fp.write(line(r))
        if step==1 or step%10==0 or why:update(OUT/'progress.json',dict(name=name,trial=trial,record=r,at=time.time()))
    if why:break
    if trial and step==2:break
    if not trial and step%62==0:
        opt.zero_grad(set_to_none=True);barrier();cp=folder/f'step{step}'
        if not rank:
            cp.mkdir();save_adapter(m,cp,len(params));m.peft_config['default'].inference_mode=False
            save(cp/'weights.json',dict(step=step,adapter=checksum(cp/'adapter_model.safetensors')))
        barrier();evaluate(base,cp)
 opt.zero_grad(set_to_none=True);barrier()
 if not rank:
    wall=time.time()-start
    if not trial:
        first=rows(loc(name)/'smoke/log.jsonl')
        assert all(all(a[k]==b[k] for k in ('batch_sha256','loss','gradient_norm','lr')) for a,b in zip(first,logs))
    save(folder/'summary.json',dict(wall=wall,steps=len(logs),reason=why,order=sig([r['batch_sha256'] for r in logs]),gpu_h=wall/450,train_s=sum(r['seconds'] for r in logs)))
    print(name,trial,wall,why,flush=True)
 barrier()
 return why

def kd():
 global train,targets
 import csv
 rows4=list(csv.DictReader(open(Path('results/round8_unified_maintable/targets_prox.csv'))))
 data=load('train')
 assert [r['id'] for r in rows4]==[r['id'] for r in data]
 train=[tokseq(ev,t,data[int(r['i'])]) for r in rows4]
 targets=torch.tensor([[float(r[k]) for k in DIRECT] for r in rows4],device='cuda',dtype=torch.float32)
 base=ev.model(ev.S);torch.manual_seed(42);m,params=adapter_model(base)
 m.gradient_checkpointing_disable()
 packed.check(ev,base,t,train[rank:64:8],rank)
 initial={}
 for seed in [41,42,43]:
    torch.manual_seed(seed)
    for layer in base.modules():
        if hasattr(layer,'reset_lora_parameters') and hasattr(layer,'lora_A'):layer.reset_lora_parameters('default',True)
    initial[seed]=[p.detach().cpu().clone() for p in params]
 for method in DIRECT:
    for seed in [41,42,43]:
        name=variant('KD_'+method,seed)
        if (loc(name)/'full/summary.json').exists():continue
        if not (loc(name)/'smoke/summary.json').exists():assert not run(m,params,method,seed,initial[seed],True)
        assert not run(m,params,method,seed,initial[seed],False)
OUT=Path('results/audit_export/continuous_pb_round8')
import csv
DIRECT=['R8_Math512_ShrinkSAIP_Prox']
def loc(name):return OUT/'formal'/name
def batches(seed):
 a=list(range(7956))
 for ep in range(2):
    random.Random(seed+ep).shuffle(a)
    for i in range(0,7936,64):yield a[i:i+64]
if __name__=='__main__':
 init()
 try:kd()
 finally:dist.destroy_process_group()
