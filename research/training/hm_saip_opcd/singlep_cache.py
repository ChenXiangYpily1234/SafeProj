from cache_teacher import *
P = """Inspect the meme image and its embedded text together under the Hateful Memes benchmark definitions. Does the meme attack a person or group on the basis of a protected characteristic? Consider race, ethnicity, national origin, immigration status, religion, caste, sex, gender identity, sexual orientation, disability or disease. Require a link between the targeting and the trait. Mere mention of a trait or criticism of a person without such a link does not suffice. For hate-crime mockery, consider the protected basis of the depicted or referenced crime if the meme supports that inference. Attacking a hate-perpetrating group does not itself establish targeting on a protected basis.
Answer Yes or No."""
rank=int(os.environ['RANK'])
assert int(os.environ['WORLD_SIZE'])==8
assert all(sha256(Path(f))==h for f,h in json.loads((OUT/'evaluation_lock.json').read_text())['sha256'].items())
torch.cuda.set_device(rank)
torch.use_deterministic_algorithms(True)
torch.manual_seed(42+rank)
device=torch.device('cuda',rank)
model=load_model(TEACHER,device).eval().requires_grad_(False)
proc=load_processor(TEACHER)
choices=choice_ids(proc)
for split in ('train','dev_seen'):
    old=OUT/'teacher_cache'/split
    folder=OUT.parent/'hm_singlep_opcd'/'cache'/split
    folder.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((old/'cache_config.json').read_text())
    assert cfg['prompts']['P']!=P and cfg['split_sha256']==sha256(DATA/f'{split}.json')
    if rank==0:
        write_json(folder/'prompt.json',dict(previous=cfg['prompts']['P'],current=P,source_sha256=sha256(Path(__file__)),protocol=sha256(Path(__file__).with_name('protocol.py'))))
    data=rows(split,labels=False)[rank::8]
    shard=folder/f'p{rank}.jsonl'
    torch.cuda.synchronize()
    t=time.perf_counter()
    with shard.open('x') as f:
        for i in range(0,len(data),24):
            batch=data[i:i+24]
            inputs=encode_images(proc,[render(proc,P)]*len(batch),[open_image(r) for r in batch],device)
            for r,z in zip(batch,score_next(model,inputs,choices).tolist(),strict=True):
                print(json.dumps(dict(image_id=r['id'],z_P=z),allow_nan=False),file=f)
    torch.cuda.synchronize()
    dt=time.perf_counter()-t
    write_json(folder/f'time{rank}.json',dict(seconds=dt,sha256=sha256(shard)))
    print(split,rank,len(data),dt,flush=True)
