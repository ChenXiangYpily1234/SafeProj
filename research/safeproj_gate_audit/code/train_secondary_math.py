"""Shared training loop with a separate target file and checkpoint tree."""
import common as c
import sys,os
c.checkref()
b=c.D/'stage_c/secondary_math';m=c.read(b/'manifest.json')
for file,key in [('targets_paired.csv','target_hash'),('planned.csv','jobs_hash')]:assert c.digest(b/file)==m[key]
src=c.D/'code/train_math.py';assert c.digest(src)==m['entry_sha']
assert sys.argv[1:]==['secondary_math']
code=src.read_text()
assert code.count("('e4','e2')")==1
code=code.replace("('e4','e2')","('e4','e2','secondary_math')")
exec(compile(code,str(src),'exec'),globals())
