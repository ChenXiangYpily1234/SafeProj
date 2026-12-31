from shared import *
def locked_models():
 f=OUT/'all_frozen_dev_thresholds.json'
 assert sha(f)==read(OUT/'freeze.lock.json')['sha']
 a=read(f)
 assert sha(L)==a['eval_sha'] and len(a['models'])==29 and a['dev_sha']==sha(OUT/'dev_summary.json')
 return a['models']
