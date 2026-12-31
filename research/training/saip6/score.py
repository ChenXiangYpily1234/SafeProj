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
data=rows(D/'inputs.jsonl')[:3400]
if "external" in sys.argv:
 import hashlib
 assert hashlib.sha256((R/"external.json").read_bytes()).hexdigest()==read(R/"sealed.json")["input"]
 data=read(R/"external.json")
# Keep exactly the original eight logical shards, lengths and batch boundaries.
# Assign intact batches to workers in increasing order of padded length.
tokens=[tokseq(ev,t,r) for r in data]
jobs=[]
for shard in range(8):
 ix=sorted(range(shard,len(data),8),key=lambda i:len(tokens[i]))
 jobs.extend(ix[j:j+8] for j in range(0,len(ix),8))
assert sorted(sum(jobs,[]))==list(range(len(data)))
jobs.sort(key=lambda x:max(len(tokens[i]) for i in x)*len(x))
seq=jobs[rank::6]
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
for stage in sys.argv[1:]:
 if stage=='fit':continue
 for r in read(R/(stage+'_freeze.json')):
    d=Path(r['folder']);f=R/'pb'/stage/(r['name']+'.f32')
    if not f.exists():score(switch(d),seq,f,True)
dist.destroy_process_group()
