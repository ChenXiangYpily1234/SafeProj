from pathlib import Path
src=Path('../round8_unified_maintable')
for task in ['evade','hm','math']:
 path='kd.py' if task=='math' else task+'/train.py'
 s='import losses as r9\n'+(src/path).read_text()
 if task=='evade':
  s=s.replace("sorted(p.stem for p in B.glob('R8_*.json'))","['R9_EVADE_KD_'+m for m in r9.methods]").replace('[42,41,43]','[41,42,43]')
  s=s[:s.index(' path=B')]+" path='E07/no_evidence';cache={'logits':r9.cache('EVADE')}\n"+s[s.index(' assert set(cache'):]
  s=s.replace("F.binary_cross_entropy_with_logits(z,t,reduction='sum')","r9.objective(k,z,t,4).sum()")
 elif task=='hm':
  s=s.replace("read(S/'targets.json')[k]","r9.cache('HM')").replace("read(S/'targets.json')","['R9_HM_KD_'+m for m in r9.methods]").replace('[42,41,43]','[41,42,43]')
  s=s.replace("F.binary_cross_entropy_with_logits(z,z.new_tensor([t[r['id']] for r in local]),reduction='sum')","r9.objective(k,z,z.new_tensor([t[r['id']] for r in local]),4).sum()")
 else:
  s=s[:s.index('    y=targets')]+'    loss=r9.objective(method,z,targets[ix],3).sum()/64\n'+s[s.index('    loss.backward'):]
  s=s[:s.index(' rows4=')]+""" data=load('train');raw9=r9.cache('Math512')
 assert list(raw9)==[r['id'] for r in data]
 train=[tokseq(ev,t,r) for r in data]
 targets=torch.tensor(list(raw9.values()),device='cuda',dtype=torch.float32)
"""+s[s.index(' base=ev.model(ev.S)'):]
  s=s[:s.index('OUT=Path(')]+"OUT=r9.R\nDIRECT=['R9_Math512_KD_'+m for m in r9.methods]\n"+s[s.index('def loc(name)'):]
  s=s.replace("folder=loc(name)/","torch.cuda.reset_peak_memory_stats();folder=loc(name)/").replace('dict(wall=wall,steps','dict(peak_bytes_rank0=torch.cuda.max_memory_allocated(),wall=wall,steps')
 if task!='math':
  s=s.replace(' torch.manual_seed(seed);m=', ' torch.cuda.reset_peak_memory_stats();torch.manual_seed(seed);m=').replace('gpu_h=seconds','peak_bytes_rank0=torch.cuda.max_memory_allocated(),gpu_h=seconds')
 s=s.replace('torch.cuda.reset_peak_memory_stats();','torch.cuda.reset_peak_memory_stats();').replace("if not rank:write(d/'summary", "r9.peak(d,rank)\n if not rank:write(d/'summary").replace('seconds=time.monotonic()-start\n if not rank:', 'seconds=time.monotonic()-start\n r9.peak(dest,rank)\n if not rank:').replace(' if not rank:\n    wall=time.time()', ' r9.peak(folder,rank)\n if not rank:\n    wall=time.time()')
 Path(path).write_text(s)
s=(src/'freeze8.py').read_text().replace("next(csv.reader(open(R/'targets_8.csv')))[2:]","['R9_Math512_KD_'+m for m in ('AMiD','CSD','AED')]")
s=s[:s.index(' for row in read(O')]+ ' assert len(out)==9\n'+s[s.index(" dump('freeze'"):]
Path('freeze8.py').write_text(s)
s=(src/'score.py').read_text().replace("Ext=read(H/'external.json'),","")
Path('score.py').write_text(s)
