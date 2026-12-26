"""Fixed-budget successor-state intervention on the previous replacement batches."""
from pathlib import Path
import argparse
import gc
from ablation import (ROOT, HERE, NEW, PARENT, SEEDS, OLD, state, cue, ERROR, freeze,
                      ServiceStream, read, lines, score, sha, load, prepare,
                      numbered_action_prompt, observe, ACTIONS)

FOLLOW=HERE/'successor_trial'


def corrected_prompt(entry,actions,old_row):
    assert entry['task_id']==old_row['source_task_id'] and entry['task_id'].startswith('train-')
    assert entry['phase']=='cycle2_adapt' and old_row['completion']=='9'
    assert state(old_row)['last_error']=='DUPLICATE_ORDER'
    original=ServiceStream().start(entry)
    for action in actions:
        original.step(action)
    assert original.success and actions[-1]=='finish' and original.events[-1]['before']==state(old_row)
    env=ServiceStream().start(entry)
    for action in actions:
        env.step(action)
        if env.view()['last_error']==ERROR:
            break
    else:
        raise ValueError('No reconciliation step')
    env.step('report_stock')
    v=env.view()
    assert v['last_error'] is None and v['order_id'] and not env.done
    assert v['reported_stock']==entry['initial_stock']-entry['quantity']
    prompt=numbered_action_prompt(observe(env),ACTIONS)
    env.step('finish')
    assert env.done and score(env)['exact']
    return prompt


def design():
    if not __debug__:
        raise RuntimeError('Run without -O.')
    prior=prepare()
    cfg={k:v for k,v in prior.items() if k not in ('variants','fits','files','protocol')}
    cfg.update(protocol='Paired follow-up on existing 43 tasks. One final checkpoint per seed.',
               intervention='For each current finish in replace, replay the same training order through the first reconciliation error, report immediately, and use the resulting observation as its input. All targets and positions are fixed.',
               source_design=sha(NEW/'design.json'),generator=sha(Path(__file__)),
               fits=[],files={})
    folder=FOLLOW/'inputs'
    assert ACTIONS[8]=='finish'
    freeze(folder/'panel.json',read(NEW/'inputs'/'panel.json'))
    records=lines(ROOT/'data'/'historical.jsonl')
    for block,count in zip(SEEDS,[11,4,7],strict=True):
        name=f'{block}_successor'
        source=f'{block}_replace'
        data=read(NEW/'inputs'/f'{source}.json')
        spec=next(m for m in prior['fits'] if m['name']==source)
        entries={x['task_id']:x for x in load(ROOT/'data'/f'{block}.json')['entries'] if x['phase']=='cycle2_adapt'}
        history={x['task']:x['actions'] for x in records if x['seed']==block and x['arm']=='jitrl' and x['phase']=='cycle2_adapt'}
        assert len(entries)==24 and entries.keys()==history.keys()
        fit=[]
        changed=[]
        for i,r in enumerate(data):
            if r['source_kind']!=OLD and r['completion']=='9':
                task=r['source_task_id']
                prompt=corrected_prompt(entries[task],history[task],r)
                assert prompt!=r['prompt']
                fit.append(dict(r,prompt=prompt))
                changed.append(i)
            else:
                fit.append(r)
        assert len(fit)==96 and len(changed)==count
        assert [r['completion'] for r in data]==[r['completion'] for r in fit]
        assert all(r==dict(s,prompt=r['prompt']) for r,s in zip(data,fit,strict=True))
        assert sum(r['source_kind']==OLD for r in fit)==32
        assert all(state(fit[i])['remaining_steps']==7 for i in changed)
        assert [i for i,r in enumerate(fit) if cue(r)]==spec['positions']
        freeze(folder/f'{name}.json',fit)
        cfg['fits'].append(dict(name=name,block=block,seed=spec['seed'],arm='successor',
                  previous_input=prior['files'][source+'.json'],cues=spec['cues'],
                  finish_positions=changed,changed=count))
    cfg['files']={f.name:sha(f) for f in sorted(folder.glob('*.json'))}
    assert len(cfg['files'])==4 and cfg['files']['panel.json']==prior['files']['panel.json']
    freeze(FOLLOW/'design.json',cfg)
    return cfg


def run(model,cfg):
    import torch
    from safetensors.torch import load_file
    import experiment as exp
    exp.TRIAL=FOLLOW
    exp.load_file=load_file
    assert sha(PARENT/'adapter_model.safetensors')==cfg['parent']
    assert all(sha(model/k)==h for k,h in read(ROOT/'data'/'backbone.json')['files'].items())
    torch.manual_seed(17)
    exp.log('Loading',model.name,torch.cuda.get_device_name())
    net=exp.Stack(model)
    exp.log('backbone loaded')
    net.verify(read(FOLLOW/'inputs'/(cfg['fits'][0]['name']+'.json'))[0]['prompt'])
    for spec in cfg['fits']:
        net.fit(spec,cfg)
    net.cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    for spec in cfg['fits']:
        net.evaluate(spec['name'])
    exp.log('three fits and evaluations complete')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path)
    arg=p.parse_args()
    cfg=design()
    for r in cfg['fits']:
        print(r,flush=True)
    if arg.model:
        run(arg.model,cfg)
