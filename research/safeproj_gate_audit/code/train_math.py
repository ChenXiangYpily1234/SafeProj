"""Run the existing Direct-KD update loop from read-only source with isolated output.
Only binding changes are target table, output root, import names and audit logging.
"""
import sys,os,types,importlib.util,hashlib,time,json
sys.modules["torchao"]=None  # no quantization, avoid incompatible optional torchao extension
from pathlib import Path
A=Path(os.environ['A']).resolve()
assert Path.cwd().resolve()==A.parent and A.name=='safeproj_gate_audit'
mode=sys.argv[1];assert mode in ('e4','e2')
root=A/'stage_c'/mode
os.environ['ROUTE']='C'
src=Path('training/saip6')
orig=src/'kd.py'
def private(name,p):
 sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
print('stage',mode,os.environ['LOCAL_RANK'],time.time(),'import',flush=True)
if mode=='e4':
 assert hashlib.sha256((root/'targets_paired.csv').read_bytes()).hexdigest()=='4c1254e007ebdbe2899939977c887a9e33eeff69f0335aabd5eecb5bc69a5ee2'
sys.argv=[str(orig),'paired']
# The historical directory contains its own six.py. Keep it distinct from the pip library.
six=private('audit_rank_layout',src/'six.py')
packed=private('audit_packing',src/'packed.py')
s=orig.read_text().replace('import packed,six','').replace("OUT=Path('results/saip_round6')","OUT=A/'stage_c'/mode")
# Validate the pre-update probability and batch order against the archived runs.
s=s.replace('    logs.append(r)', '''    if step==1 and not rank:
        if mode=='e4':
            rr=Path('results/saip_round6/formal')/('KD_'+method.removesuffix('Half')+'_'+str(seed))/'full/log.jsonl'
        else:rr=Path('results/saip_round5/formal')/('KD_S3_'+str(seed))/'full/log.jsonl'
        with rr.open() as stream: ref=json.loads(next(stream))
        assert ref['batch_sha256']==r['batch_sha256'] and ref['lr']==r['lr']
        print('initial scores',method,seed,ref['p'],r['p'],flush=True)
    logs.append(r)''')
s=s.replace(" initial[seed]=[p.detach().cpu().clone() for p in params]"," initial[seed]=[p.detach().cpu().clone() for p in params]\n    if not rank: print('initial LoRA digest',seed,hashlib.sha256(b''.join(v.view(torch.uint8).numpy().tobytes() for v in initial[seed])).hexdigest(),flush=True)")
assert 'OUT=A/' in s and 'initial scores' in s
if os.environ['LOCAL_RANK']=='0':print('training source',hashlib.sha256(s.encode()).hexdigest(),root,flush=True)
exec(compile(s,str(orig),'exec'),globals())
