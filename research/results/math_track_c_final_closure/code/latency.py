from gate import *
import evaluator_c as ev, probes,torch,gc,math
from scipy.special import expit
@torch.inference_mode()
def run():
 a=locked_models()
 assert (OUT/'blind/complete.json').exists()
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
 torch.cuda.set_device(0);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 data=load('dev');order=np.random.default_rng(42).permutation(500)[:110].tolist()
 student=a['OP_SAIP_Unnorm_42']
 assert checksum(Path(student['folder'])/'adapter_model.safetensors')==student['adapter_sha']
 results={}
 for name,path,adapter in [('Teacher',ev.T,None),('SAIP42',ev.S,student['folder']),('Probes',ev.T,None)]:
    m=ev.model(path,adapter);t=ev.tokenizer(path);suffix=endpoint(t)
    V=m.lm_head.weight[:len(t)].float() if name=='Probes' else None
    times=[]
    for j,i in enumerate(order):
        r=data[i];G=len(r['steps']);nt=0
        if j==10:torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();start=time.perf_counter()
        if V is None:z=ev.score(m,t,[tokseq(ev,t,r)]).item()
        else:
            scores=[]
            for g in range(G+1):
                p=probes.enc(t,r,g)
                d=probes.generate(m,t,V,[p])[0]
                nt+=d['check_tokens']
                scores.append(ev.score(m,t,[p+d['check_ids']+suffix]).item())
            z=scores[0];num=.25*z;den=.25
            for x in sorted(scores[1:]):
                if x>=z:break
                num+=.75*x;den+=.75;z=num/den
        prob=expit(z);torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
        assert math.isfinite(z)
        if j>=10:times.append(ms)
        print(line(dict(name=name,index=i,ordinal=j,steps=G,check_tokens=nt,warmup=j<10,ms=ms)).strip(),flush=True)
    results[name]=dict(mean=float(np.mean(times)),p50=float(np.median(times)),p95=float(np.percentile(times,95)),throughput=1000/float(np.mean(times)),GB=torch.cuda.max_memory_allocated()/1e9,measurements=times)
    del V,m;gc.collect();torch.cuda.empty_cache()
 for d in results.values():d['speedup']=results['Probes']['mean']/d['mean']
 save(OUT/'latency.json',dict(order=order,warmup=10,seed=42,results=results,student=student))
if __name__=='__main__':run()
