"""Freeze the user's reduced empirical risk computation without changing older studies."""
from common import *
from datetime import datetime,timezone
root=D/'stage_c/gate800'
packet=root/'registration_50.json'
mainset=['HM_Qwen3','EVADE_Qwen3','PB512_512']
cases=mainset+['PB128_128','PB512_128','PB128_512']
modes=['Raw','Full','direct','prox','teacher_tail']
def locked(first=False):
 checkref()
 src=['u800_lock.py','continuous_gate800_50.py','continuous_gate.py','bootstrap.py','train_math.py','train_hm.py','train_800_math.py','train_800_hm.py','run_800_math.sh','run_800_hm.sh','u800_hm.py','math_select.py','score_math.py','hm_sdpa.py','gates.py','targets.py']
 spec=dict(replaces=digest(root/'registration.json'),trigger='User requested 800 instead of 10000 Dev resamples for the cross-task continuous gate, with a smaller tail. Follow-up explicitly specifies 50 worst of 800 (6.25%). Supersede the 40-draw registration before fitting any such weights. Original experiments, 10000 evaluation bootstraps, registrations and checkpoints are not changed.',
  exposure='Historical arm results, new 10000/500 teacher rule and primary task outcomes known. This is a requested budget replacement. Fixed now before any fit or new student. No untouched evaluation. No selection between 800 and 10000 after seeing results.',
  policy='Original teacher_tail, no student input, 800 full-size Dev cluster draws per setting, 50 worst, arithmetic mean excess over Raw. Fixed seed 42. Independent rerun of the original stratified generator for 800 draws. Same gamma, cap, right derivative and D=0 fallback. No rounding. NumPy portable continuous_gate800_50.py is canonical. Exact full precision stored. Final targets formed as q0+rho*(q1-q0).',
  group='PB by whole problem. HM and EVADE by whole content groups stratified by negative/positive/mixed labels. Preserve per-row loss averaging including multiplicity. Do not take prefixes of separately generated visual strata. No other risk levels, counts or seeds for the operational rule.',
  verification='All 16 Table15 fits, global optimality via independently formed dual certificate, comparison to corresponding stored 10000 solver. Also inspect the same secondary teacher caches and cross-fits without training when applicable. Number of 800-draw Monte Carlo simulations for precision diagnostic is separate from the locked single fit. No refitting by Monte Carlo seed selection.',
  primary=mainset,all_student_contrasts=cases,precedence='Main tasks, then the two other E2 PB settings, then the previous transposed-budget PB transfer. All 16 Table15: reuse matched students wherever exact. No training for other teachers or unmatched protocols. No new teacher caching, tuning, or E4 screen. The alternative two-student method remains a diagnostic, not part of the teacher-only deployment.',
  baselines=modes,deltas='800 rule minus same-evaluation Raw, Full, continuous direct, continuous prox, original 10000 teacher rule. Also check matched HM Raw and Full kernel. Brier primary, AUROC auxiliary. Mean across 41,42,43, SD, AP, F1, ECE, Platt. Same models get IDENTICAL. Preserve all seed directions. Separate HM unseen and MATH-391 from Test. 10000 evaluation group draws. No Test inputs in training or gate fitting.',
  tests='Exploratory paired centered two-sided bootstrap and 95% interval using E6 code. Separate locked family of 6*5*2=60 slots with absent or identical contributions equal to 1 for Holm only. Primary mean and three-task Brier differences descriptive, fixed-student paired by task. No confidence claims about fresh tasks or training randomness.',
  protocol='Same K0 as original continuous. New mathematical arms use identical R6 trainer and six ranks, Dev Brier selection among 62/124/186/248. HM same 8 rank no_cudnn and Dev AUROC selection epochs 1/2/3. EVADE fixed 58 at existing matched endpoint if exact. No change to models, temperatures, constraints, losses, targets except rho, or splittings. All student metrics require actual frozen matched trajectories.',
  budget='Only distinct teacher-rule targets within these 6 settings. Reuse before training. Up to 18 jobs before deduplication. No new jobs for the student surrogate. 8 GPUs maximum. This replaces only the user-facing continuous procedure for future use. Legacy 10000 is retained under original protocol.',
  sources={rel(p):digest(p) for p in [*[D/'code'/s for s in src],D/'stage_c/continuous/registered.json',D/'continuous_transfer.csv',D/'gate_audit.csv',D/'protocol_frozen.json']})
 if first and not packet.exists():dumpjson(packet,dict(utc=datetime.now(timezone.utc).isoformat(),**spec))
 v=read(packet);v.pop('utc')
 assert v==spec
 return digest(packet)
if __name__=='__main__':print(locked(True))
