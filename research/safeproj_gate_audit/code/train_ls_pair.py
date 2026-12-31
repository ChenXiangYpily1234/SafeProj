"""Rebind the existing training wrapper without changing updates or RNG."""
import common as c
import sys
c.checkref()
mode='continuous/ls_pair'
root=c.D/'stage_c'/mode
obj=c.read(root/'manifest.json')
for p,h in obj['hashes'].items():assert c.digest(p)==h,p
assert c.digest(root/'targets_paired.csv')==obj['target_hash'] and c.digest(root/'planned.csv')==obj['plan_hash']
assert c.digest(root/'manifest.json')==(root/'sha256.txt').read_text().strip()
src=c.D/'code/train_math.py'
assert sys.argv[1:]==[mode]
s=src.read_text()
assert s.count("('e4','e2')")==1
s=s.replace("('e4','e2')","('e4','e2','continuous/ls_pair')")
exec(compile(s,str(src),'exec'),globals())
