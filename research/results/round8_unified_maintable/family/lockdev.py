import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import freeze8 as f
import numpy as np
d=Path(sys.argv[1])
rows=json.load(open('../datasets/evade-bench/dev_seen.json'))
a=[r for i in range(8) for r in map(json.loads,open(d/f'dev_{i}.jsonl'))]
ix={r['id']:r['z'] for r in a};assert len(a)==len(ix)==500
z=np.array([ix[r['id']] for r in rows])
v=f.freeze(np.array([r['label'] for r in rows]),z)
if (d/'adapter.safetensors').exists():v.update(step=58,sha=f.sha(d/'adapter.safetensors'))
(d/'frozen.json').write_text(json.dumps(v,allow_nan=False))
