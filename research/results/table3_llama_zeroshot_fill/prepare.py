"""Freeze the original blind inputs and the separate PRM dev split on CPU."""
from pathlib import Path
from functools import partial
import hashlib, json, csv, datetime, os
import numpy as np
import evaluator_c as ev
from student import llama_init, tok_llama
import transformers,tokenizers

out=Path(__file__).resolve().parent
R=out.parent
A=R/'acl_arr_rebuttal_exp'
L=A/'llama_family'
C=R/'math_track_c_final_closure'
B=C/'blind'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert os.environ['CUDA_VISIBLE_DEVICES']==''
pair=read(A/'gate/scan.json')['pair']
assert [Path(m['path']).name for m in pair] == ['Llama-3.1-8B-Instruct','Llama-3.2-3B-Instruct']
for m in pair:
    files=list(Path(m['path']).glob('model-*.safetensors'))
    assert len(files)==m['shards'] and sum(f.stat().st_size for f in files)==m['bytes']
    assert m['tokens']==[9642,2822]
t=llama_init(ev)
assert ev.S==pair[1]['path']
clock=next(r for r in csv.DictReader((A/'gpu_hours.csv').open()) if r['task']=='llama_blind' and r['status']=='done')
def datestr(col):
    return datetime.datetime.fromtimestamp(float(clock[col]),datetime.timezone.utc).strftime('%d %b %Y')
date=datestr('start')
assert date==datestr('end')=='15 Dec 2026'
t.apply_chat_template=partial(t.apply_chat_template,date_string=date)
blind=B/'inputs.jsonl'
assert sha(blind)==read(B/'manifest.json')['sha']
rows=list(map(json.loads,blind.open()))
assert len(rows)==7400
dev=R/'math_prm800k_seed42/data/dev.jsonl'
assert sha(dev)==read(dev.parent/'manifest.json')['sha256'][dev.name]
datasets={'pb':rows[:3400],'dev':list(map(json.loads,dev.open()))}
assert len(datasets['dev'])==500
meta=dict(pair=pair, tokenizer=ev.S, system=ev.SYSTEM, template_date=date, date_source=clock,
          date_basis='Reconstructed from the recorded blind run UTC date and the dynamic date in the student template. No saved prompt strings.',
          prompt='Problem: {problem}\nCandidate solution:\nStep 1: {step1}\n...\nIs the candidate a complete, correct solution with valid reasoning and a correct final answer? Answer only Yes or No.',
          tok_llama='apply_chat_template(add_generation_prompt=True,tokenize=False), encode(add_special_tokens=False)',
          max_length=None, truncation=False, generate=False, padding='left, EOS', pad_id=t.pad_token_id,
          transformers=transformers.__version__,tokenizers=tokenizers.__version__,
          sources={str(p):sha(p) for p in [blind,dev,L/'blindgpu.py',L/'student.py',L/'kd.py',L/'stats.py',A/'gate/scan.json',A/'gpu_hours.csv',A/'env.sh',C/'code/evaluator_c.py',C/'code/blindstats.py',Path(ev.S)/'chat_template.jinja',Path(ev.S)/'tokenizer.json',Path(__file__)]})
for split,ds in datasets.items():
    seq=[tok_llama(ev,t,row) for row in ds]
    lengths=np.array(list(map(len,seq)),dtype=np.int32)
    ids=np.array([r['id'] for r in ds])
    assert len(set(ids))==len(ds)
    flat=np.concatenate([np.asarray(x,dtype='<i4') for x in seq])
    if split=='pb':
        assert hashlib.sha256(flat[:lengths[0]].tobytes()).hexdigest()=='2490e4153305d4f2df2ce324276deaf1d08e07e6882c4bd7220bb90a113fc791'
    path=out/(split+'_tokens.npz')
    with path.open('xb') as f:
        np.savez(f,ids=ids,flat=flat,lengths=lengths)
    meta[split]=dict(path=str(path),sha256=sha(path),n=len(ds),min_length=int(lengths.min()),max_observed=int(lengths.max()),median=float(np.median(lengths)),tokens=int(lengths.sum()))
    print(split,meta[split],flush=True)
with (out/'protocol.json').open('x') as f:
    json.dump(meta,f,indent=2)
