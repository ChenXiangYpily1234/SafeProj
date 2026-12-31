"""Local InternVL dependencies. Keep model source files immutable and imports offline."""
import os,sys,types,importlib,importlib.machinery
from pathlib import Path
A=Path(os.environ['A']);ROOT=A.parent
sys.modules['torchao']=None
DIST=ROOT.parent/'models/vllm-venv/lib/python3.12/site-packages'
# Use only the needed SentencePiece extension from the other local environment.
for n in ['sentencepiece','sentencepiece.libs','sentencepiece-0.2.3.dist-info']:
 if not (A/'runtime'/n).exists():
  try:(A/'runtime'/n).symlink_to(DIST/n,target_is_directory=True)
  except FileExistsError:pass
import torch,torchvision,transformers,peft
try:import timm
except ImportError:
 # Only dependency of local vision source is rowwise stochastic depth.
 # IV2.5 rate 0, dispatches nn.Identity; IV3 uses per-sample dropout when training.
 class DropPath(torch.nn.Module):
  def __init__(self,drop_prob=0.,scale_by_keep=True):
   super().__init__();self.drop_prob=drop_prob;assert scale_by_keep
  def forward(self,x):return torchvision.ops.stochastic_depth(x,self.drop_prob,'row',self.training)
 for n in ['timm','timm.models','timm.models.layers','timm.layers']:
  m=types.ModuleType(n);m.__spec__=importlib.machinery.ModuleSpec(n,None);m.DropPath=DropPath
  sys.modules[n]=m
sys.path.insert(0,str(ROOT/'training/hateful_memes'))
from internvl.backend import Processor,load_model
if __name__=='__main__':
 import json
 print('runtime',torch.__version__,transformers.__version__,peft.__version__)
 for pair in ['InternVL25','InternVL3_14B']:
  d=ROOT/'results/evade_cross_model'/pair
  s=list(json.loads((d/'phase0.json').read_text()).values())[1]
  p=Processor(s['path'])
  print(pair,p.image_tokens,p.decision_ids())
