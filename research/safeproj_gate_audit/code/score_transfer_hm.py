"""Share the T21 single-image scorer with the original Raw re-evaluation."""
import sys
import common as c
import hm35_eval as ev
from hm35_transfer import loc,validate
def run():
 src=c.Path(ev.__file__)
 s=src.read_text()
 s=s[s.index('def score():'):s.index('def summarize():')]
 k=' spec=read(lock)'
 assert s.count(k)==1 and s.count('spec[\'jobs\']')==1
 s=s.replace(k," spec=read(OLD_PROTOCOL)\n spec['jobs']=read(lock)['score']")
 code=compile(s,str(src),'exec')
 if sys.argv[1:]==['check']:
  print('T21 paired eval',c.sha(s.encode()));return
 assert sys.argv[1:]==['eval']
 validate(True)
 selected=loc/'selected.json'
 assert c.read(selected)['manifest']==c.digest(loc/'manifest.json')
 ns=dict(vars(ev),place=loc,lock=selected,OLD_PROTOCOL=ev.lock)
 exec(code,ns)
 ns['score']()
if __name__=='__main__':run()
