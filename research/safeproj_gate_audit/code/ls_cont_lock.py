"""One follow-up continuous pair, fixed after the historical screen, before new students."""
from common import *
from datetime import datetime,timezone
base=D/'stage_c/continuous/ls_pair';stem='ls_pair'
def frozen(init=False):
 checkref()
 c=sorted([v for v in table(D/'disagreement_settings.csv') if v['selected']=='True'],key=lambda v:int(v['priority']))
 assert [v['candidate'] for v in c]==['R6_Llama_512_512','R6_Llama_128_512']
 e=table(D/'stage_c/initial_run_matrix.csv')
 assert sum(v['status']=='NOT_RUN' for v in e)==6 and len(e)==12
 first=c[0];v=only_record(first['candidate'])
 assert abs(float(v['r_plain'])-float(first['gamma']))<1e-13 and abs(float(v['r_prox'])-(2*float(first['gamma'])-1))<1e-13
 spec=dict(status='Supplementary exploratory after seeing historical and new E4 tier results and risk reversal. Original preregistration, discrete analyses and frozen hypothesis families unchanged. New continuous student predictions do not exist at registration.',
   rule='First selected E4 candidate, sorted by original frozen priority. No reranking by Test. Both eligible candidates disclosed. Only capacity for one full pair, no third arm, hyperparameter tuning or repeated training.',
   budget='12 new E4 training jobs total maximum. 6 historical E4 jobs reused, 6 new tier students already trained. One supplemental 2x3 continuous pair fills remaining 6. Six ranks 0..5, 8 GPU total maximum.',
   candidates=[r['candidate'] for r in c],selected=first['candidate'],ordered_arms={'LC11Direct':v['r_plain'],'LC11Prox':v['r_prox']},
   training='R6 K=0, same original Raw and Full cache, same Train IDs, LoRA, update math, BF16/FP32, six ranks. Seeds 41,42,43. Verify LR, batches and pre-update p against LS11 by seed, require distinct new targets. Min Dev Brier among 62/124/186/248, earlier ties. Score only after locking selectors.',
   contrasts=[['LC11Prox','LC11Direct'],['LC11Prox','LS11Half'],['LC11Direct','LS11'],['LC11Prox','LS11'],['LC11Direct','LS11Half'],['LS11Half','LS11']],
   inference='ProcessBench original 3400 and MATH391 original 3128 answers, paired 10000 problem-level bootstrap, fixed seeds. One separate Holm family 5 contrasts x 2 metrics x 2 populations = 20. First contrast ProcessBench Brier is focus. Last contrast is original E4, copy existing tests without refitting or mixing families. Compute uncalibrated AUROC, AP, F1, ECE and Platt Brier as elsewhere. Give every seed, cluster intervals and same Dev decomposition. Show movement in training targets and student behavior side by side. No new independent holdout claimed.',
   sources={rel(p):digest(p) for p in [D/'code/ls_cont_lock.py',D/'protocol_frozen.json',D/'candidate_registry.csv',D/'disagreement_settings.csv',D/'stage_c/initial_run_matrix.csv',D/'minimum_movement.csv',R6/'targets_CD.csv',D/'stage_c/e4/targets_paired.csv',D/'code/train_math.py',D/'code/math_select.py',D/'code/significance.py']})
 dest=base/'registered.json'
 if init and not dest.exists():
  assert not (base/'formal').exists() and not (D/'stage_c/locks/ls_pair.json').exists()
  dumpjson(dest,dict(utc=datetime.now(timezone.utc).isoformat(),**spec))
 obj=read(dest);obj.pop('utc');assert obj==spec
 return spec
def only_record(k):
 v,=[x for x in table(D/'minimum_movement.csv') if x['setting']==k]
 return v
if __name__=='__main__':print(frozen(True)['ordered_arms'],digest(base/'registered.json'))
