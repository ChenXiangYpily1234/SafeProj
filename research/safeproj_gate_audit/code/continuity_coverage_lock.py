"""After all 16 full-Dev decisions, close every remaining trainable missing control."""
from universal_lock import scope,base
from common import *
from datetime import datetime,timezone
fp=base/'coverage_lock.json'
def bind(register=False):
 sc=scope()
 fixed={'scope':'Secondary coverage only. All 16 Table 15 teacher-only decisions, direct and proximal continuous and teacher_tail. Keep original five core cases, student_tail scope and family frozen. Decisions and statuses already visible. No sampling or tuning on outcomes. No new teacher. No additional discrete runs.',
 'status':'14/16 have Train input. Two remaining gaps after core continuous training and original endpoint repair are addressed regardless of sign or magnitude. HM InternVL3 and PB1024/512 have no verified Train pair and stay untrained. All saturated controls reuse the same students where possible.',
 'PB':'PB128_512: both standard methods clip to Full. New empirical tail weight is interior. Train only this missing arm on 6 original ranks for seeds 41/42/43, full precision weight, same 248 updates, original min Dev Brier selection. Report PB plus historical MATH391.',
 'HM':'HM_Qwen35: true SINGLE, w=.85, T=4, not old second-prompt-only z_saip. Only original direct gate is interior. Use actual Qwen3.5-2B training script, same 7 ranks, one epoch 133 updates, same archived task prompt, same fixed seed order. Before reusing Raw, verify archived Raw Dev re-evaluation and exact logged loss/norm at update 10. Continue from the same trial if numerical execution differs. Current runtime / library deviations explicit. Do not rerun if the reference passed. Keep old models and evaluation unchanged. HM seen/unseen same checkpoint.',
 'inference':'Only actual models. 3 paired seeds, primary uncalibrated Brier, secondary AUROC, six metrics. Paired group intervals exploratory only. Do not include in any E6 or five-setting confirmatory claim.',
 'budget':'3 math, 3 HM, up to 3 HM Raw only if fail numerical equivalence, no other cases. Scope continuous controls for generality, independent from E4 disagreement cap. At most 8 GPUs. No dataset or manuscript writes.',
 'freeze':sc,'inputs':{k:digest(D/k) for k in ['continuous_transfer.csv','continuous_equivalence.csv','stage_c/continuous/weights_lock.json','stage_c/hm35_raw/protocol.json','code/continuity_coverage_lock.py']}}
 if register and not fp.is_file():dumpjson(fp,dict(utc=datetime.now(timezone.utc).isoformat(),**fixed))
 src=read(fp);src.pop('utc');assert src==fixed
 return digest(fp)
if __name__=='__main__':print(bind(True))
