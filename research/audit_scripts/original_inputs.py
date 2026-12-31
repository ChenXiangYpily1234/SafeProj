"""Recover the original keyed files used by the historical paired-score pipeline.
Keep only requested arrays. Never include MATH391 or alternate HM warmup results.
"""
from plan import *
import sys,numpy as np,collections,zipfile
def run(d):
 inv=read(d/'configs/inventory_matched.csv')
 by=collections.defaultdict(list)
 for r in inv:by[r['aligned_npz']].append(r)
 audit={(v['run_id'],v['split']):v for v in read(d/'summaries/prediction_audit.csv')}
 out=[]
 for s,rr in by.items():
  p=Path(s);assert p.stem==rr[0]['uid'] and p.parent==G/'predictions'
  h=sha(p);keep=sorted(set(x['split'] for x in rr))
  assert set(keep)<={'dev','test','unseen'}
  dst=Path('bootstrap/historical/paired_inputs')/p.name
  (d/dst).parent.mkdir(exist_ok=True,parents=True)
  with np.load(p,allow_pickle=False) as f:q={k:f[k] for k in keep}
  np.savez_compressed(d/dst,**q)
  for r in rr:
   part=r['recovered_split'];rid=r['recovered_run'];ref=audit[rid,part];a=q[r['split']]
   assert np.isfinite(a).all() and a.shape==(int(ref['expected']),) and np.array_equal(a,a.astype('<f4')) and digest(a.astype('<f4').tobytes())==ref['margin_sha256_f32']
   assert np.array_equal(a,np.array([v['logit_margin'] for v in jl(d/ref['file'])]))
   out.append(dict(run_id=rid,split=part,source=s,source_sha256=h,source_key=r['split'],packed_file=str(dst),dtype=str(a.dtype),n=len(a),uid=p.stem,margin_sha256_f32=ref['margin_sha256_f32'],sample_id_sha256=ref['index_sha256'],prediction_file=ref['file'],status='VERIFIED'))
 assert len(out)==276
 dump(d/'bootstrap/original_input_index.csv',out)
 # Independent archive match for nonprimary R14 replay. Preserve exact historical score distinctions.
 archive=Path('history/legacy_files/R14_MR-GSM8K_actual.zip');ah=sha(archive);replay=[]
 with zipfile.ZipFile(archive) as z:
  for v in read(d/'candidates/replay_comparison.csv'):
   path=Path(v['source']);key='pb/'+path.name
   assert digest(z.read(key))==v['sha256']
   replay.append(dict(name=v['name'],member=key,archive=str(archive),archive_sha256=ah,member_sha256=v['sha256'],packed_path=v['packed_path'],status='MISMATCH',reason='Same bytes as the R14 replay, not the paper scoring pass.'))
 dump(d/'candidates/replay_in_backup.csv',replay)
 print('archived inputs',len(by),len(out),'R14 archive confirmations',len(replay))
if __name__=='__main__':run(Path(sys.argv[1]))
