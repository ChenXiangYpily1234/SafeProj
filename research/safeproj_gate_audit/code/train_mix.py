"""R6 function and optimizer, binding changes are limited to the audit output tree."""
import common as c
import sys
c.checkref();root=c.D/'stage_c/mix_match'
man=c.read(root/'manifest.json')
for name,key in [('targets_paired.csv','target_hash'),('planned.csv','jobs_hash')]:
 assert c.digest(root/name)==man[key]
src=c.D/'code/train_math.py';assert c.digest(src)==man['entry_sha']
assert sys.argv[1:]==['mix_match']
s=src.read_text()
assert s.count("('e4','e2')")==1
s=s.replace("('e4','e2')","('e4','e2','mix_match')")
exec(compile(s,str(src),'exec'),globals())
