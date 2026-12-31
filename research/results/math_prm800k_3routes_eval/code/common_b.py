"""Paths and immutable inputs. Only train and dev are admitted to this run."""
import os,sys,json,time,hashlib,math,socket,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
OUT=HERE.parent
ROOT=OUT.parents[1]
R=ROOT/'results/math_prm800k_seed42'
DATA=R/'data'
V=R/'short_cot_dev_v2'
K=R/'cache_short_cot_128t'
L=ROOT/'training/math_saip/locked/evaluate_math_8gpu_fp32.py'
H=ROOT/'training/hm_saip_opcd'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sig(d):return hashlib.sha256(json.dumps(d,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return [json.loads(x) for x in f]
def unique(p,body):
    p.parent.mkdir(exist_ok=True,parents=True)
    if isinstance(body,str):body=body.encode()
    if p.exists():
        assert p.read_bytes()==body, str(p)
        return
    tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.partial')
    with tmp.open('xb') as f:
        f.write(body);f.flush();os.fsync(f.fileno())
    try:os.link(tmp,p)
    finally:tmp.unlink(missing_ok=True)
def save(p,d):unique(p,json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def line(d):return json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
def update(p,d):
    tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,p)
def load(split):
    assert split in ['train','dev']
    p=DATA/f'{split}.jsonl';assert sha(p)==manifest['sha256'][p.name]
    d=rows(p)
    assert len(d)==len(set(x['id'] for x in d))==manifest[split]['n']
    assert all(set(x)=={'id','group','steps','problem'} for x in d)
    assert sum(len(x['steps']) for x in d)==(106070 if split=='train' else 6350)
    return d
pins={DATA/'manifest.json':'0814e88bb3f9e5e44b5402786234240960f3df54ef130bfa0cf58ab4491d9426',
    V/'worker.py':'7fd741ce48150b5e9ff07d115bbd094cfd599eec039976ebbce5d59f07ecb99c',
    V/'protocol_b.py':'1d85b0abd404cf50cfb6c6c31bce65c204e216a82e810f2969713999ae612809',
    V/'protocol.json':'b6532674265e188b9c5664896c4b9152eabad63f5747082796d77f137114e940',
    L:'278d70f6eacf8783316d2c19c3e70de283b5e18a100d952e5a19756dc7e671a3',
    V/'b128/dev.jsonl':'afc0d1dcb19ce4f06a3eb0e0a9511a3039378c9f85f783c206d5801548ca8cc8',
    V/'audit_compare.json':'3696c0654d533c5218107090489aff40a443627806336f8a156073442c56cd64'}
for path,b in pins.items():assert sha(path)==b,path
manifest=read(DATA/'manifest.json')
protocol=read(V/'protocol.json')
assert read(V/'audit_compare.json')['primary_gate']['b128']['passed']
SUFFIX='</think><answer>\n'
assert protocol['B']['prompts']['fixed_readout_suffix']==SUFFIX
TT=ROOT.parent/'models/Qwen3-VL-8B-Instruct'
