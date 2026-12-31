from gate import *
from student import llama_init,tok_llama
import evaluator_c as ev,torch,torch.distributed as dist,gc,datetime,inspect
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
D=OUT/'blind'
def execute():
 S=Path(__file__).resolve().parent;models=read(S/'math_models.json');rank=ev.setup()
 torch.backends.cudnn.allow_tf32=False
 assert not torch.backends.cuda.matmul.allow_tf32
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=datetime.timedelta(minutes=30))
 t=llama_init(ev)
 
 assert sha(D/'inputs.jsonl')==read(D/'manifest.json')['sha']
 data=rows(D/'inputs.jsonl')
 assert len(data)==7400 and all(set(x)=={'id','problem','steps'} for x in data)
 data=data[:3400]
 seq=[tok_llama(ev,t,x) for x in data[rank::8]]
 ix=sorted(range(len(seq)),key=lambda j:len(seq[j]))
 peft=None;m=ev.model(ev.S)
 for name,a in models.items():
    folder=S/'blind'/name;folder.mkdir(exist_ok=True,parents=True)
    dist.barrier();start=time.time()
    if name in REF:
        m=ev.model(ev.T if name=='Teacher' else ev.S)
    else:
        path=Path(a['folder']);file=path/'adapter_model.safetensors'
        if not rank:assert checksum(file)==a['adapter_sha']
        if peft is None:peft=PeftModel.from_pretrained(m,str(path),is_trainable=False)
        state=load_file(file,device='cpu')
        res=set_peft_model_state_dict(peft,state)
        assert not res.unexpected_keys
        actual=get_peft_model_state_dict(peft,save_embedding_layers=False)
        assert actual.keys()==state.keys() and all(torch.equal(actual[k].cpu(),v) for k,v in state.items())
        del actual,state
        m=peft.get_base_model().eval()
    dist.barrier()
    out=folder/f'rank{rank}.f32'
    if not out.exists():
        z=np.empty(len(ix),'f')
        with torch.inference_mode():
            for k in range(0,len(ix),8):
                idx=ix[k:k+8]
                z[idx]=ev.score(m,t,[seq[j] for j in idx]).tolist()
        assert np.isfinite(z).all()
        unique(out,z.tobytes())
    dist.barrier()
    if not rank and not (folder/'metrics.json').exists():
        z=np.empty(len(data),'f')
        for k in range(8):z[k::8]=np.fromfile(folder/f'rank{k}.f32','f')
        unique(folder/'scores.f32',z.tobytes())
        info=dict(name=name,wall=time.time()-start,sha=sha(folder/'scores.f32'),pb=qa(z[:3400]))
        save(folder/'metrics.json',info);print(info,flush=True)
    if name=='Teacher':del m;gc.collect();torch.cuda.empty_cache()
    dist.barrier()
 if not rank:save(S/'blind/complete.json',{n:sha(S/'blind'/n/'metrics.json') for n in models})
 dist.destroy_process_group()
if __name__=='__main__':execute()
