import sys, csv
sys.path.insert(0,'results/math_track_c_final_closure/code')
from shared import *
import evaluator_c as ev,torch,torch.distributed as dist,datetime
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
D=OUT/'blind';R=Path('results/saip_round6');P=Path('results/saip_round4')
import six
rank=six.setup()
dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=datetime.timedelta(minutes=30))
t=ev.tokenizer(ev.S)
assert endpoint(t)==endpoint(ev.tokenizer(ev.T))
assert sha(D/'inputs.jsonl')==read(D/'manifest.json')['sha']
import hashlib,time
H=R;R=Path(__file__).parent
torch.backends.cudnn.allow_tf32=False
assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision()=='highest'
assert sha(R/'freeze.csv')==(R/'dev.lock').read_text()
assert sha(H/'external.json')==read(H/'sealed.json')['input']
inputs=rows(D/'inputs.jsonl')
assert len(inputs)==7400 and all(r['id']==f'{i//8}:{i%8}' for i,r in enumerate(inputs[3400:]))
idx391=read(R/'math391_indices.json');assert len(idx391)==3128
sets=dict(PB=inputs[:3400],Math=[inputs[3400+i] for i in idx391])
plans={}
for task,data in sets.items():
 tokens=[tokseq(ev,t,r) for r in data]
 jobs=[]
 for i in sorted(range(len(data)),key=lambda j:len(tokens[j]),reverse=True):
    if not jobs or len(jobs[-1])>=min(32,max(1,16384//len(tokens[jobs[-1][0]]))):jobs.append([])
    jobs[-1].append(i)
 work=[[] for _ in range(8)];cost=[0]*8
 for job in sorted(jobs,key=lambda j:len(j)*len(tokens[j[0]]),reverse=True):
    a=int(np.argmin(cost));cost[a]+=len(job)*len(tokens[job[0]]);work[a].append(job)
 assert sorted(sum(jobs,[]))==list(range(len(data)))
 plans[task]=tokens,work[rank]
base=ev.model(ev.S);peft=None
def switch(path):
 global peft
 file=path/'adapter_model.safetensors'
 if not rank:assert checksum(file)==read(path/'weights.json')['adapter']
 if peft is None:peft=PeftModel.from_pretrained(base,str(path),is_trainable=False)
 state=load_file(file,device='cpu')
 res=set_peft_model_state_dict(peft,state)
 actual=get_peft_model_state_dict(peft,save_embedding_layers=False)
 assert not res.unexpected_keys and actual.keys()==state.keys() and all(torch.equal(actual[k].cpu(),v) for k,v in state.items())
 return peft.get_base_model().eval()
@torch.inference_mode()
def score(m,s,f,ordered):
 if f.exists():return
 z=np.zeros(len(data),dtype=np.float32)
 for u in s:
    z[u]=ev.score(m,t,[tokens[h] for h in u]).tolist()
 assert np.isfinite(z).all()
 # Only one rank holds a nonzero score at any given position.
 a=torch.from_numpy(z).cuda()
 dist.reduce(a,dst=0,op=dist.ReduceOp.SUM)
 if not rank:
    unique(f,a.cpu().numpy().tobytes());print(f,flush=True)
 dist.barrier()
for row in csv.DictReader(open(R/'freeze.csv')):
 if row['method'] in ('P10','P30','QM00','QM01'):continue
 tasks=[k for k in sets if not (R/k/(row['name']+'.f32')).exists()]
 if row['method']=='S9':tasks=[k for k in tasks if k=='Math']
 if not tasks:continue
 dist.barrier();start=time.time()
 m=switch(Path(row['folder']));assert m.model.embed_tokens.weight.dtype==torch.bfloat16
 dist.barrier()
 for stage in tasks:
    data=sets[stage];tokens,seq=plans[stage];f=R/stage/(row['name']+'.f32')
    tick=time.time()
    score(m,seq,f,True)
    if not rank:
        with open(R/'timing.jsonl','a') as a:a.write(json.dumps(dict(name=row['name'],task=stage,load=tick-start if stage==tasks[0] else 0,seconds=time.time()-tick,sha=sha(f)))+'\n')
dist.destroy_process_group()
