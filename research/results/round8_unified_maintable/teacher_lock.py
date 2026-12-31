from freeze8 import *
db={}
for f in ['pilot','new']:db.update(data(Path('results/saip_round3')/f))
z=np.array([db[i,0,512]['z'] for i in range(500)])
assert abs(risk(y,expit(z/3))-.1472226589225331)<1e-12
(R/'teacher.lock').write_text(json.dumps(freeze(y,z)))
