from project import *
R=Path(__file__).parent
ids,d=read_train(P/'kd')
z,b=d[1]
raw=expit(z/3);sa=solver(z,b)()
old=list(csv.DictReader(open(P/'E28_targets.csv')))
assert ids==[v['id'] for v in old]
for q,k in [(raw,'S3'),(sa,'S4')]:assert max(abs(q-[float(v[k]) for v in old]))<1e-12
with open(R/'targets_8.csv','x') as f:
 w=csv.writer(f);w.writerow(['i','id',*['R8_Math512_'+m for m in ('ProductAND','R2Guard','VetoRaw','ShrinkSAIP_DevRho')]])
 w.writerows(zip(range(len(ids)),ids,expit(b/3).prod(1),expit(z/3+np.log((1+expit(b/3))/2).sum(1)),z,raw+.742344*(sa-raw)))
