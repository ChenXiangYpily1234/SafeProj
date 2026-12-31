"""Use local Transformers 5.3.0 for multimodal reproducibility checks.
PEFT 0.17 imports a removed Gemma-only prefix-tuning cache. Fail if ever called.
This code path is unused by LoRA on Qwen models with use_cache=False.
"""
import sys
sys.modules['torchao']=None
import transformers as tr
from transformers import Qwen3VLForConditionalGeneration,Qwen3_5ForConditionalGeneration,AutoProcessor
from transformers import Cache, DynamicCache, EncoderDecoderCache, PreTrainedModel
tr=sys.modules['transformers']
class UnsupportedPrefixCache:
 def __init__(self,*args,**kwargs):raise RuntimeError("Gemma prompt tuning not supported")
if not hasattr(tr,'HybridCache'):tr.HybridCache=UnsupportedPrefixCache
from transformers import HybridCache
import peft
