"""Keep all cohorts and all pairs in descriptive diagnostics, before new student scoring."""
from continuity_coverage_lock import bind,base
from common import *
from datetime import datetime, timezone
path=base/'diagnostics.json'
def check(init=False):
 s=dict(scope='Post hoc reproducibility, decomposition and transport checks only. All older outcomes have been seen. No new algorithm, no score-based training or tuning; continuous test evaluation of new weights has not started at design time.',
  settings='All Table 15 settings on which frozen continuous decisions have matched 3-seed measurements. Record missing cases as missing. Use original split and evaluation roles, actual selected models, same test and transfer sample lists. No trimming or new holdout.',
  primary='Use existing 50-slot analysis unchanged. Secondary diagnostics carry no new p-value or causal claim.',
  diagnostics='With aligned Dev student predictions and q0+rho*(q1-q0), verify all three seeds and their means separately, record four decomposition terms and paired changes versus matched Raw with 10,000 cluster percentiles. Dev ranking against test ranking for each predeclared continuous contrast. No student selection. Use actual predictions for these contrasts. No estimates at intermediate weights.',
  attribution='For all nonidentical available continuous pairs in registered comparisons and all comparisons vs Raw and Full, decompose the ordinary mean student Brier change by label, Train question or recovered content-group match, and PB domain. Verify the sum of per-stratum contributions matches original all-row results. Keep original rows and count overlapping clusters. Compare primary and secondary historical splits on identical selected checkpoints where both were measured. Report alternative evaluation separately.',
  provenance=dict(coverage=bind(),source=digest(D/'code/continuous_diagnostic_lock.py'),computation=digest(D/'code/continuous_results.py')))
 if init and not path.exists():dumpjson(path,dict(utc=datetime.now(timezone.utc).isoformat(),**s))
 data=read(path);data.pop('utc');assert s==data
 return digest(path)
if __name__=='__main__':print(check(True))
