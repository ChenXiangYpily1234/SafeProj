"""Read only headers of array files, Parquet metadata, and first records of gzipped text."""
import csv,os,re,sys,gzip,json,zipfile,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pyarrow.parquet as pq
W=Path(sys.argv[1])
def peek(r):
 p,n,t=r; k=Path(p).suffix.lower()
 try:
  if k=='.npz':
   with zipfile.ZipFile(p) as f:info=','.join(v.removesuffix('.npy') for v in f.namelist())[:1500]
  elif k=='.npy':
   with open(p,'rb') as f:
    shape,_,dt=np.lib.format._read_array_header(f,np.lib.format.read_magic(f))
   info=str(shape)+' '+str(dt)
  elif k=='.parquet':
   pf=pq.ParquetFile(p)
   info=str(pf.metadata.num_rows)+' '+','.join(pf.schema.names)
  elif k=='.gz':
   with gzip.open(p,'rb') as f:
    b=f.readline(2**20)
    try:info=','.join(json.loads(b).keys())
    except:info='non-JSONL gzip'
  return [p,n,info,'OK']
 except Exception as e:return [p,n,'',str(e)[:150]]
a=[r for r in csv.reader(open(W/'ls.tsv'),delimiter='\t') if r[2]=='file' and r[0].endswith(('.npy','.npz','.parquet','.gz')) and not r[0].endswith('.tar.gz') and '/lib/' not in r[0]]
with ThreadPoolExecutor(8) as pool,(W/'formats.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','size','metadata','status']);w.writerows(pool.map(peek,a))
