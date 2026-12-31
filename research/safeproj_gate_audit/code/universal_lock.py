"""Pre-commit secondary transport checks for the unchanged continuous rule."""
from continuous_lock import *
p=base/'transfer_scope.json'
def scope(init=False):
 _,reg=binding()
 obj=dict(after='User explicitly requested a general method after the five core weights were computed. Historical outcomes already visible. No new algorithm or tuning. No new teacher. This is a diagnostic, not an independent validation.',
  include='All Table 15 settings and the remaining cached Dev inputs enumerated by stability.sets. Deduplicate names that are exact Table 15 replays as in E3. Present Table 15 separately. Existing E4 training cap and E6 unchanged.',
  procedure='Identical empirical upper 5% mean excess objective, 10000 whole group draws for every dataset, closed [0,1] with Raw guards. Compare to direct and proximal continuous, raw and full. No discretization, no change of tail fraction, no held-out student outcomes in fitting.',
  checks='5 group folds per Dev. Seed 42 independent strata shuffle, assign whole groups cyclically with rolling offset. Math groups by problem, vision group-label strata. Refit on 4 folds using the same number of training units as those available (with replacement, fixed strata, seed 42). Score targets only on omitted fold rows. Average across all out-of-fold rows, not a mean of fold means. Train-side T, rules and original search fixed. Folds are diagnostic, not a guarantee. Never present target or affine prediction as a real student.',
  students='Map full-Dev teacher-only weights to existing three-seed students by exact original training target and protocol, plus frozen extension. Record all missing instead of dropping. Two-reference version only on the five original scopes. Report paired differences, worst loss relative to Raw and example-wise uncertainties in separate files. No outcome-dependent change to the original five weights.',
  provenance={k:digest(D/k) for k in ('stage_c/continuous/registered.json','stage_c/continuous/weights_lock.json','code/continuous_fit.py','code/stability.py','code/universal_lock.py','disagreement_settings.csv')})
 if init and not p.exists():dumpjson(p,dict(utc=datetime.now(timezone.utc).isoformat(),**obj))
 old=read(p);old.pop('utc');assert old==obj
 return digest(p)
if __name__=='__main__':print(scope(True))
