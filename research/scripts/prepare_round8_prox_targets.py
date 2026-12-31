import csv
from pathlib import Path
import numpy as np
from scipy.special import expit

root=Path(__file__).resolve().parents[1]
src=root/'results/round8_unified_maintable/targets_8.csv'
out=root/'results/round8_unified_maintable/targets_prox.csv'
gamma=0.7423437940443419
rho=0.4846875880886838
rows=list(csv.DictReader(src.open()))
for r in rows:
    z=float(r['R8_Math512_VetoRaw'])
    raw=float(expit(z/3.0))
    sh=float(r['R8_Math512_ShrinkSAIP_DevRho'])
    sa=raw+(sh-raw)/gamma
    r['R8_Math512_ShrinkSAIP_Prox']=float(np.clip(raw+rho*(sa-raw),1e-6,1-1e-6))
fields=['i','id','R8_Math512_ShrinkSAIP_Prox']
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
meta=out.with_suffix('.meta.json')
meta.write_text('{"gamma_raw": %.16g, "rho_prox": %.16g, "formula": "raw + rho*(sa-raw)", "source": "targets_8.csv"}\n' % (gamma,rho))
print(out, len(rows), rho)
