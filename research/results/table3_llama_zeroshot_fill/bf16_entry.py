"""Disable optional torchao quantization plugin for the native bfloat16 checkpoints."""
import sys, runpy
from pathlib import Path
sys.modules['torchao']=None
from transformers.utils import is_torchao_available
assert not is_torchao_available()
from transformers import LlamaForCausalLM
if __name__=='__main__':
    print('BF16 only, optional torchao quantizer off. Model class loaded.',flush=True)
    runpy.run_path(str(Path(__file__).with_name('forward.py')),run_name='__main__')
