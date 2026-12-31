"""Additional continuous-only research branch after user direction.
E1--E8 and their registered scope remain intact. Historical Test sets have already been viewed.
"""
from common import *
from datetime import datetime,timezone
base=D/'stage_c/continuous'
lock=base/'registered.json'
CASES=('HM_seen_rescored','EVADE','PB128_128','PB512_512','PB512_128')
OPTIONS=('direct','prox','teacher_tail','student_tail')
CONTRASTS=(('teacher_tail','direct'),('teacher_tail','prox'),('student_tail','direct'),('student_tail','prox'),('student_tail','teacher_tail'))
def spec():
 return dict(trigger='Follow-up user request to use continuous decisions only and improve the gate. This distinct exploratory branch does not modify any earlier registered method, E4 screen, E6 slots or paper files.',
  exposure='Already observed historical and new student outcomes including E2 PB, E3, E4. Not a blind or untouched test. Registration before computing any new tail weights or inspecting their trained students. Do not use Test for weights, retries, acceptance, dropping cases, ranking methods or redesign.',
  comparison='One continuous risk criterion with two fixed sources of information. Direct-KD K=0 for every arm. Only target changes. Named baselines are exact continuous Direct and continuous Prox. No rounding, grids, perturbation sweeps or post hoc selection.',
  cases=CASES,reason='All five specified E2 tasks/budgets. No candidate screening. HM seen uses a common inference environment; unseen is a diagnostic with same checkpoints. Additional MATH-391 diagnostic for these same math students.',
  policies=OPTIONS,mandatory_comparisons=CONTRASTS,
  data='Use E3 full-size 10000 paired group resamples, seed 42. PB by question, vision by complete content groups stratified by negative, positive and mixed groups. Row weighted mean within each draw. No recaching, no editing original data.',
  teacher='On each draw b, compute D_b=mean((q1-q0)^2) and C_b=mean((y-q0)*(q1-q0)). Excess risk over Raw is D_b*r*r - 2*C_b*r. Use the declared SAIP endpoints, T, alpha, rubric and existing cache.',
  proxy='For the student-informed variant only, use final-step Raw and Full Dev students before any Dev selection (HM original epoch 3, PB step 248, EVADE unique final). Replace q0,q1 with p0_s,p1_s; mean coefficients over three seeds within a draw. This affine response only selects rho. It is never a student result or deployed model. Same pair of extra reference arms required per seed when not already trained. Measure misfit on Dev after actual training. No tuning of the proxy.',
  criterion='For a source X, F_X(r) is the arithmetic mean of the 500 LARGEST excess Briers over the 10000 draws (empirical upper tail expectation at .95). Fix .95 once to match a one-sided 5% stress fraction. Ties at the cutoff contribute identical excess. Not an independent confidence bound. No penalty constant search.',
  feasible='0<=r<=1, original full Dev teacher excess <=0 and F_teacher(r)<=0. D=0 on full Dev forces r=0. Degenerate draws have zero excess. Keep all draws. This guard applies only to new procedures, never to comparison baselines.',
  decision='teacher_tail minimizes F_teacher on the feasible interval, student_tail minimizes F_student on the same interval. Select smaller minimizer under flat ties. At r>0 order by rD-2C, ties by larger D for right derivative. At zero take the right limit. Monotone root bisection to floating-point adjacency or 120 iterations. Recheck caps, derivative condition, original estimates, draw indices and target hashes. No epsilon changes.',
  training='q_train=q0+rho*(q1-q0). If cast-identical targets, protocol and seed already represented, reuse. Any genuinely distinct weight requires three actual KD students with original initialization, device layout, optimizer, rank, order, precision, steps and checkpoint criterion. No interpolated predictions reported as results. No use of Test to select checkpoints. HM uses paired BF16 recovery kernel if needed.',
  verification='Check each selected actual model on Dev against its two-reference affine prediction, storing residual RMS and signed Brier gap. Separate final step from Dev-selected checkpoint. Decompose exact student risk into target, imitation, cross terms. Report target dominance failures and student harm. No claims of universal optimality.',
  reporting='Primary Brier, secondary AUROC, per-seed and sample SD; AP, macro F1, ECE15, Platt Brier. Fixed paired student sample uncertainty, bootstrap as in E6. One exploratory Holm family across 5x5x2=50 slots with identical/missing p held at 1 only internally. Report fixed five tasks individually, standard three-task macro as context. No replacement of E1--E8.',
  budget='This extension covers two continuous calculations in five settings. Up to 30 student runs before exact reuse, only missing targets, seeds 41 42 43, no new teachers. Historical discrete E4 budget unchanged. Max 8 physical GPUs. Exclude any run without matching protocol from inferred benefits.',
  deadline='2026-12-29T03:24:02Z',
  source={k:digest(D/k) for k in ('registration.sha256','gate_audit.csv','dev_stability.csv','code/continuous_lock.py','code/bootstrap.py','code/gates.py','code/targets.py','stage_c/e3_cp/extension.json')})
def binding(register=False):
 checkref()
 job=spec()
 if register and not lock.exists():dumpjson(lock,dict(utc=datetime.now(timezone.utc).isoformat(),**job))
 state=read(lock);ts=state.pop('utc')
 assert state==json.loads(json.dumps(job))
 return ts,digest(lock)
if __name__=='__main__':
 assert sys.argv[1:]==['register']
 print(binding(True))
