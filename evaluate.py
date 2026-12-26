"""Read-only paired 27B evaluation. Each batch has identical token lengths, no padding."""
import argparse, time
from collections import defaultdict
from protocol import ROOT, Path, SEEDS, ServiceStream, cases, sha, read, observe, ACTIONS, json, lines
from action_prompt import numbered_action_prompt

def run(model, adapters, dest, batch):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from qwen38_qlora_core import load_model, prompt_ids
    hashes = read(ROOT/'data'/'adapters.json')
    if batch < 1:
        raise ValueError('Bad batch size')
    dest.mkdir(parents=True, exist_ok=True)
    config = {'model':model.name,'config':sha(model/'config.json'),'batch':batch,
              'adapters':hashes, 'scripts':{f.name:sha(f) for f in
                [Path(__file__), ROOT/'protocol.py', *sorted((ROOT/'engine').glob('*.py'))]},
              'cases':{f.name:sha(f) for f in sorted((ROOT/'data').glob('2*.json'))}}
    lock = dest/'config.json'
    if lock.exists() and read(lock)!=config:
        raise ValueError('Use a clean output folder for this configuration')
    lock.write_text(json.dumps(config,indent=2),encoding='utf8')
    print('Loading frozen model',flush=True)
    tok,net,digits = load_model(model, adapters/'parent')
    base = net.get_base_model()
    head = base.lm_head
    weight = head._hf_hook.weights_map['weight'] if head.weight.device.type=='meta' else head.weight
    rows = weight[digits].to('cuda')
    if head.bias is not None:
        raise ValueError('Expected unbiased LM head')
    with torch.inference_mode():
        for role in ['parent',*map(str,SEEDS)]:
            path = adapters/role/'adapter_model.safetensors'
            if sha(path)!=hashes[role]:
                raise ValueError('Wrong checkpoint')
            weights = load_file(str(path))
            if role!='parent':
                set_peft_model_state_dict(net,weights.copy())
            actual = get_peft_model_state_dict(net)
            if actual.keys()!=weights.keys() or any(not torch.equal(actual[k].cpu().float(),v.float()) for k,v in weights.items()):
                raise ValueError('Adapter weights were not exactly restored')
            net.eval()
            for seed in SEEDS if role=='parent' else [int(role)]:
                start = time.time()
                fp = dest/f'{role}_{seed}.jsonl'
                done = {(r['i'],r['view']) for r in lines(fp)} if fp.exists() else set()
                envs = {k:ServiceStream().start(e) for k,e in cases(seed).items() if k not in done}
                traces = defaultdict(list)
                cache = {}
                while envs:
                    groups = defaultdict(list)
                    for k,env in envs.items():
                        obs = observe(env)
                        if obs not in cache:
                            ids = prompt_ids(tok,numbered_action_prompt(obs,ACTIONS))
                            groups[ids.shape[1]].append((obs,ids))
                    for group in groups.values():
                        unique = list(dict(group).items())
                        for off in range(0,len(unique),batch):
                            chunk = unique[off:off+batch]
                            ids = torch.cat([v for _,v in chunk])
                            hidden = base.model(input_ids=ids).last_hidden_state[:,-1]
                            scores = torch.nn.functional.linear(hidden.to(rows.dtype),rows).float().cpu().tolist()
                            for (obs,_),scores_i in zip(chunk,scores,strict=True):
                                cache[obs]=scores_i
                    for k,env in list(envs.items()):
                        logits = cache[observe(env)]
                        traces[k].append(logits)
                        env.step(ACTIONS[max(range(9),key=logits.__getitem__)])
                        if env.done:
                            result = dict(role=role,seed=seed,i=k[0],view=k[1],logits=traces[k],
                                          actions=[e['action'] for e in env.events],success=env.success)
                            with fp.open('a',encoding='utf8') as out:
                                out.write(json.dumps(result,allow_nan=False)+'\n')
                            del envs[k]
                    print(role,seed,'remaining',len(envs),'unique',len(cache),'seconds',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--adapters',type=Path,default=ROOT/'adapters')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch',type=int,default=6)
    a=p.parse_args()
    run(a.model,a.adapters,a.output,a.batch)
