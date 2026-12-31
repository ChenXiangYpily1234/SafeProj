import sys, csv
sys.path.insert(0,'results/math_track_c_final_closure/code')
from shared import *
import evaluator_c as ev,torch,torch.distributed as dist,datetime
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
D=OUT/'blind';R=Path('results/saip_round5');P=Path('results/saip_round4')
rank=ev.setup()
dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=datetime.timedelta(minutes=30))
t=ev.tokenizer(ev.S)
assert endpoint(t)==endpoint(ev.tokenizer(ev.T))
assert sha(D/'inputs.jsonl')==read(D/'manifest.json')['sha']
data=rows(D/'inputs.jsonl')[:3400]
seq=[tokseq(ev,t,x) for x in data[rank::8]]
train=load('train')
sub=[tokseq(ev,t,train[int(r['i'])]) for r in list(csv.DictReader(open(P/'E25_targets.csv')))[rank::8]]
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
 ix=sorted(range(len(s)),key=lambda j:len(s[j])) if ordered else list(range(len(s)))
 z=np.empty(len(s),'f')
 for j in range(0,len(ix),8):
    u=ix[j:j+8];z[u]=ev.score(m,t,[s[h] for h in u]).tolist()
 assert np.isfinite(z).all()
 a=torch.from_numpy(z).cuda()
 b=torch.empty(8*len(s),device='cuda');dist.all_gather_into_tensor(b,a)
 if not rank:
    zz=b.reshape(8,-1).T.contiguous().cpu().numpy();unique(f,zz.tobytes());print(f,flush=True)
 dist.barrier()
if 'fit' in sys.argv:
 for k in range(1,7):score(base,sub,R/'Afit'/f'S{k}/0.f32',False)
 for k in range(1,7):
    for j in [4,8,12,16]:
        file=R/'Afit'/f'S{k}/{j}.f32'
        if not file.exists():score(switch(P/'student'/f'KD_S{k}_42/full/step{j}'),sub,file,False)
for stage in sys.argv[1:]:
 if stage=='fit':continue
 for r in read(R/(stage+'_freeze.json')):
    d=Path(r['folder']);f=R/'pb'/stage/(r['name']+'.f32')
    if not f.exists():score(switch(d),seq,f,True)
dist.destroy_process_group()
