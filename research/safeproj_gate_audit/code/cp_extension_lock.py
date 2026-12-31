"""Post hoc E3/E5 robustness registration. No effect on frozen primary experiments."""
from common import *
from datetime import datetime,timezone
CP=D/'stage_c/e3_cp'
spec=dict(before='Observed E3 primary and E4 as well as archival midpoint and endpoints. Registered before additional checkpoint scoring. Exploratory sensitivity, no new significance family.',scope=['HM_seen_rescored','HM_unseen','PB128_128','PB512_512','PB512_128','PB128_512'],setting='All primary E3 datasets with Dev-based checkpoint selection plus other two trainable Qwen math budgets. EVADE is fixed after 58 steps. Exclude E4 missing Raw. No extra training. No new teacher.',selection='Same 10000 clustered Dev draws used for decisions. For each arm and seed reselect epoch among 1/2/3 with greatest archived Dev AUROC (HM), step among 62/124/186/248 with lowest original Dev Brier (PB). First in ties. Hold training, T, alpha, teacher, rubric and all other choices fixed. Selection uses no Test metric. Use original training Dev logits even for HM, then same 4.57.3 evaluation on both HM splits. Reuse saved predictions for the specific checkpoint whenever available and protocol agrees. Evaluate only extra student checkpoints selected at least once by a realized choice in any of the three sizes. All or no output per matched comparison, no dropping draws. Compare paired mean Brier and AUROC over seeds. No p-value, no dependence of main E3 on extension.',metric='Prox - Direct, all draws and conditional disagreement, fixed original checkpoint vs reselect checkpoint on the same Dev resample. Verify same decision gives exactly zero. Quantiles describe Dev selection only.',diagnostic='E5 PB: additionally evaluate Dev decomposition at each matched step (62/124/186/248) regardless of selected checkpoints to inspect checkpoint-selection dependence. No new evaluation splits. E3/E4 PB: descriptive attribution to all normalized Train-overlap strata and domains, preserve all rows, no new holdout claim.',budget='At most 90 additional PB checkpoint inferences on 3400 rows, 18 HM Dev/seen/unseen inferences. Forecast PB <=4.3 GPU h + HM <=0.4 GPU h forward passes, excluding loads. Up to 8 cards. No teacher or student training.',anchor=digest(D/'registration.sha256'))
if __name__=='__main__':
 checkref();p=out('stage_c/e3_cp/extension.json')
 if p.exists():
  obj=read(p);obj.pop('utc');assert obj==spec
 else:
  dumpjson(p,dict(utc=datetime.now(timezone.utc).isoformat(),**spec))
 print('post hoc extension',digest(p),read(p)['utc'])

