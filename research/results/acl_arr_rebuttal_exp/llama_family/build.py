from pathlib import Path
L=Path(__file__).parent;A=L.parent
s=(A/'llama.py').read_text().split('a=stage(0,50,True)')[0]
s=s.replace("G=S/'gate'","G=S/'train'").replace("read(G/'scan.json')","read(S.parent/'gate/scan.json')").replace("data/dev.jsonl","data/train.jsonl").replace("assert len(dev)==500 and sum(len(r['steps']) for r in dev)==6350","assert len(dev)==7956 and read(S.parent/'gate/gate.json')['original']['passed']")
s=s.replace('range(0,len(jobs),24)','range(0,len(jobs),48)').replace('k:k+24','k:k+48')
s+="""
a=stage(0,len(dev),False)
if not rank:save(G/'train.jsonl',a)
dist.destroy_process_group()
"""
(L/'cache.py').write_text(s)
s=(A/'mathkd.py').read_text()
s=s.replace("t=ev.tokenizer(ev.S);assert endpoint(t)==endpoint(ev.tokenizer(ev.T))","t=llama_init(ev)").replace('y=torch.sigmoid(targets[ix,0]/3+(1-(step-1)/247)*z.detach())','y=targets[ix,DIRECT.index(method)]').replace('from lora import *','from lora import *\nfrom student import llama_init,tok_llama').replace('tokseq(ev,t,r)','tok_llama(ev,t,r)')
(L/'kd.py').write_text(s)
(L/'pin.py').write_text((A/'pin.py').read_text().replace("[('KD_VetoRaw',None)]","[('KD_'+m,None) for m in read(S/'math/preregister.json')['methods']]"))
s=(A/'blindgpu.py').read_text().replace('from gate import *','from gate import *\nfrom student import llama_init,tok_llama').replace('t=ev.tokenizer(ev.S)','t=llama_init(ev)').replace('assert endpoint(t)==endpoint(ev.tokenizer(ev.T))','').replace('tokseq(ev,t,x)','tok_llama(ev,t,x)').replace('len(data)==7400','len(data)==7400').replace(' seq=[',' data=data[:3400]\n seq=[').replace(',math=qa(z[3400:])','')
(L/'blindgpu.py').write_text(s)
