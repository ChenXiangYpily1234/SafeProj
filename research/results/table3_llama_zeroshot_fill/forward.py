"""Score the two base models sequentially. All outputs use exclusive creation."""
import gc, hashlib, json, os, random, socket, time
from pathlib import Path
import numpy as np
import torch, transformers
import evaluator_c as ev
from student import llama_init

out=Path(__file__).resolve().parent
run=Path(os.environ['RUN_DIR'])
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,data):
    with p.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
def emit(p,z):
    assert np.isfinite(z).all() and z.dtype==np.float32
    with p.open('xb') as f:
        np.save(f,z,allow_pickle=False)
    assert np.array_equal(z,np.load(p,allow_pickle=False))
    return dict(path=str(p),sha256=sha(p),n=len(z))

anchors=read(out/'anchors.json')['anchors']
assert len(anchors)==5
protocol=read(out/'protocol.json')
assert all(sha(p)==h for p,h in protocol['sources'].items())
assert transformers.__version__==protocol['transformers']
assert torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0)
gpu_id=str(props.uuid).lower().removeprefix('gpu-')
assert gpu_id==os.environ['IDLE_UUID'].lower().removeprefix('gpu-'), (gpu_id,os.environ['IDLE_UUID'])
torch.cuda.set_device(0)
torch.manual_seed(42)
random.seed(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)
assert torch.get_float32_matmul_precision()=='highest'
tok=llama_init(ev)
ev.T,student=(x['path'] for x in protocol['pair'])
assert ev.S==student and tok.pad_token_id==protocol['pad_id']
seqs={}
for split in ('pb','dev'):
    d=protocol[split]
    assert d['sha256']==sha(d['path'])
    with np.load(d['path'],allow_pickle=False) as f:
        seqs[split]=[a.tolist() for a in np.split(f['flat'],np.cumsum(f['lengths'])[:-1])]
    assert len(seqs[split])==d['n']
meta=dict(gpu=props.name,uuid=gpu_id,host=socket.gethostname(),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
    run=str(run),torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,
    dtype='bfloat16',attention='sdpa',head='FP32 linear on last hidden state, Yes - No',tf32=False,deterministic=True,
    adapter=None,training=False,batching='8 virtual strided ranks processed sequentially on one GPU; stable sort by token length within each PB rank; dev unsorted; batch size 8',
    sources={str(p):sha(p) for p in [out/'protocol.json',out/'anchors.json',out/'run.sh',Path(__file__)]})
print('READY',meta,flush=True)
save(run/'environment.json',meta)
results={}
for role,path in [('frozen_teacher',ev.T),('zero_shot_student',ev.S)]:
    start=time.monotonic()
    print('LOADING',role,path,flush=True)
    assert not (Path(path)/'adapter_config.json').exists()
    m=ev.model(path)
    assert not m.training and m.dtype==torch.bfloat16 and not any(p.requires_grad for p in m.parameters())
    assert m.config._attn_implementation=='sdpa'
    model_info=dict(model=path,config_sha256=sha(Path(path)/'config.json'))
    with torch.inference_mode():
        for split in ('dev','pb'):
            seq=seqs[split]
            z=np.full(len(seq),np.nan,dtype=np.float32)
            for rank in range(8):
                ix=list(range(rank,len(seq),8))
                if split=='pb':
                    ix.sort(key=lambda j:len(seq[j]))
                for k in range(0,len(ix),8):
                    idx=ix[k:k+8]
                    v=ev.score(m,tok,[seq[j] for j in idx])
                    assert v.dtype==torch.float32
                    z[idx]=v.tolist()
                assert np.isfinite(z[rank::8]).all()
                print(role,split,'rank',rank,'scored',int(np.isfinite(z).sum()),'elapsed',round(time.monotonic()-start,1),flush=True)
            model_info[split]=emit(run/f'{role}_{split}.npy',z)
    model_info['seconds']=time.monotonic()-start
    results[role]=model_info
    save(run/f'{role}.json',model_info)
    del m
    gc.collect()
    torch.cuda.empty_cache()
save(out/'inference_complete.json',dict(environment=meta,results=results))
print('COMPLETE',results,flush=True)
