from project import *
def load(p):return np.fromfile(p,'f').astype(float)
dev=list(csv.DictReader(open('results/saip_round3/dev_index.csv')))
y=np.array([int(r['label']) for r in dev])
def freeze():
 old={r['name']:int(r['step']) for r in csv.DictReader(open(P/'formal_freeze.csv'))}
 result=[];jobs={};ext=[]
 for root in [P,O]:
  for p in sorted((root/'formal').glob('KD_*/full/summary.json')):
   d=p.parent;_,m,s=d.parent.name.split('_')
   if root==O and m.startswith('S'):continue
   if root==P and not m.startswith('S'):continue
   name=m+'_'+s
   sm=json.loads(p.read_text());assert sm['steps']==248 and not sm['reason']
   ref=json.loads((P/'formal'/f'KD_S2_{s}/full/summary.json').read_text());assert sm['order']==ref['order']
   def loss(step):return ((expit(load(d/f'step{step}/dev.f32'))-y)**2).mean()
   best=min([62,124,186,248],key=loss)
   if root==P:assert old['formal_'+name]==best
   ext.append(dict(name=name,folder=str(d/f'step{best}')))
   for rule in (['best','124','248'] if m in ['S2','S5','S8','S4'] else ['best']):
    step=best if rule=='best' else int(rule)
    key=name+'_'+str(step);folder=str(d/f'step{step}')
    file=O/'pb/all'/f'{key}.f32'
    if root==P and step==best:file=P/'pb/formal'/f'formal_{name}.f32'
    elif not file.exists():jobs[key]=dict(name=key,folder=folder)
    result.append(dict(method=m,seed=int(s),rule=rule,step=step,folder=folder,file=str(file),dev=loss(step),wall=sm['wall']))
 save('selection',result)
 for stage,seq in [('all',list(jobs.values())),('external',ext)]:
  (O/'pb'/stage).mkdir(parents=True,exist_ok=True)
  (O/(stage+'_freeze.json')).write_text(json.dumps(seq))
 print(len(ext),len(jobs))
if __name__=='__main__':freeze()
