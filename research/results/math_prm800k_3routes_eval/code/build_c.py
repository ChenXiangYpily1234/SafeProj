from pathlib import Path
def transform(name,edits):
 s=Path(name+'.py').read_text()
 for a,b in edits:
    assert a in s,a
    s=s.replace(a,b)
 Path(name+'_c.py').write_text(s)
transform('evaluator',[
 ('Qwen3VLForConditionalGeneration','AutoModelForCausalLM'),
 ("MODELS=ROOT.parent/'models'","MODELS=ROOT.parent/'models'"),
 ("S=MODELS/'Qwen3-VL-2B-Instruct'\nT=MODELS/'Qwen3-VL-8B-Instruct'","T,S=map(Path,json.loads((Path(__file__).resolve().parents[1]/'phase0_audit.json').read_text())['models']['pairs'][0])"),
 ('add_generation_prompt=True)','add_generation_prompt=True,enable_thinking=False).removesuffix(\'<think>\\n\\n</think>\\n\\n\')'),
 ('m.model.language_model(','m.model('),('m.lm_head.weight.float()','m.lm_head.weight[:len(t)].float()')])
transform('graph_engine',[
 ('qwen3_vl.modeling_qwen3_vl','qwen3.modeling_qwen3'),
 ('def forward(self,hidden_states,position_embeddings,attention_mask=None,position_ids=None,','def forward(self,hidden_states,attention_mask=None,position_ids=None,position_embeddings=None,'),
 ('self.eager(hidden_states,position_embeddings,attention_mask','self.eager(hidden_states,position_embeddings=position_embeddings,attention_mask'),
 ('m.model.language_model.','m.model.'),('m.lm_head.weight.detach().float()','m.lm_head.weight[:len(t)].detach().float()')])
transform('workflow',[
 ("L=HERE/'evaluator.py'","L=HERE/'evaluator_c.py'"),
 ("    assert route in ('A','B')","    assert route=='C' and read(OUT/'C_cache/train/static.json')['passed']"),
 ("raw=rows(K/'train.jsonl')","raw=rows(OUT/'C_cache/train/scores.jsonl')"),
 ("p=SHARED/'projections.jsonl'","p=SHARED/'projections_c.jsonl'"),
 ("    import evaluator","    import evaluator_c as evaluator")])
transform('train_math',[
 ('from workflow import','from workflow_c import'),('from graph_engine import','from graph_engine_c import'),
 ('model.language_model.','model.layers.'),('base.config.text_config.num_hidden_layers','base.config.num_hidden_layers'),
 ('".language_model."','".layers."'),('boundary.json','boundary_c.json'),('workflow.py','workflow_c.py'),
 ('graph_engine.py','graph_engine_c.py'),('.lm_head.weight.detach().float()', '.lm_head.weight[:len(t)].detach().float()')])
transform('project',[('from workflow import','from workflow_c import'),("xs=rows(K/'train.jsonl')","xs=rows(OUT/'C_cache/train/scores.jsonl')"),('projections.jsonl','projections_c.jsonl')])
transform('boundary',[('from workflow import','from workflow_c import'),('boundary.json','boundary_c.json')])
transform('supervise',[("HERE/'train_math.py'","HERE/'train_math_c.py'"),("cpu('check_run.py'","cpu('check_run_c.py'")])
transform('check_run',[('from paired_eval import *','from paired_eval import *\nimport dev_metrics\ndev_metrics.L=HERE/"evaluator_c.py"')])
transform('extend',[('from supervise import','from supervise_c import')])
