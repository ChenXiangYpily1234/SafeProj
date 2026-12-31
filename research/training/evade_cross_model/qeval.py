def evaluate(environment):
 globals().update(environment)
 assert mode in ('dev','blind')
 teacher=key=='teacher'
 m=init(int(not teacher))
 if key in keys:
  epoch=int(sys.argv[3])
  if mode=='blind':assert epoch==freeze[key]['epoch']
  dest=R/key/'full'/f'epoch{epoch}'
  cfg=LoraConfig.from_pretrained(dest)
  assert cfg.r==64 and cfg.lora_alpha==128 and set(cfg.target_modules)=={n.split('.')[-1] for n in models[1]['targets']}
  cfg.target_modules=set(models[1]['targets'])
  adapter=get_peft_model(m,cfg)
  params={n.replace('.default.weight','.weight'):v for n,v in adapter.named_parameters() if '.lora_' in n}
  with safe_open(dest/'adapter_model.safetensors',framework='pt') as f,torch.no_grad():
   assert set(params)==set(f.keys()) and len(params)==2*len(models[1]['targets'])
   for n,v in params.items():
    src=f.get_tensor(n)
    assert src.shape==v.shape and torch.isfinite(src).all()
    v.copy_(src)
  m=adapter.get_base_model().eval()
 elif teacher:
  prefix=read(R/'cache_dev/prompts0.json')['first'];verify(prefix)
 else:assert key=='zero'
 dist.barrier();start=time.monotonic()
 with torch.inference_mode(),(out/f'{rank}.jsonl').open('x') as f:
  for r in rows[rank::8]:
   im=image(r)
   if mode=='dev' and not teacher and 'packer' in environment:
    packed,items=packer.group([im],public)
    _,e,tr=next(sample(m,packed,1))
    verdict=packer.repack(items[0],render(e=e))
   elif teacher:e='';tr=False;verdict=pack(im,prefix)
   else:
    _,e,tr=next(sample(m,pack(im,render()),1));verdict=pack(im,render(e=e))
   z=score(m,verdict).item()
   f.write(json.dumps(dict(image_id=r['id'],label=r['label'],logit_fp32=z,prob=1/(1+math.exp(-z)),evidence_text=e,is_truncated=tr),ensure_ascii=False)+'\n')
 torch.cuda.synchronize()
 save(out/f'{rank}.time.json',dict(seconds=time.monotonic()-start))
 dist.barrier()
