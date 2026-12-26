"""Paired follow-up on the locked panel. Never modify the original trial."""
import argparse
import random
from pathlib import Path
from collections import Counter
from design import (HERE, ROOT, TRIAL, SEEDS, PARENT, read, lines, load, sha, plan,
                    sample, freeze, ServiceStream, score, observe, ACTIONS, numbered_action_prompt)
from repair import state, export
from audit import ERROR

NEW = HERE / 'ablation_trial'
ARMS = ('single', 'replace')
OLD = 'cycle1_train_replay'


def cue(row):
    return row['source_kind'] != OLD and state(row)['last_error'] == ERROR


def verified_targets(entries, history):
    targets = set()
    singles = []
    for h in history:
        e = entries[h['task']]
        assert e['phase'] == 'cycle2_adapt' and e['task_id'].startswith('train-')
        env = ServiceStream().start(e)
        for a in h['actions']:
            env.step(a)
            if env.view()['last_error'] == ERROR:
                prompt = numbered_action_prompt(observe(env), ACTIONS)
                env.step('report_stock')
                env.step('finish')
                assert env.done and score(env)['exact']
                targets.add((h['task'],prompt))
                break
        else:
            raise ValueError('Missing public trigger')
        demos, _ = export(e, h['actions'])
        reports = [r for r in demos if r['completion']=='8']
        assert len(reports)==3 and reports[0]==reports[1]==reports[2] and cue(reports[0])
        assert (h['task'], reports[0]['prompt']) in targets
        # Remove only the two repeated reports, preserving order and every other label.
        keep = True
        for r in demos:
            if r['completion']=='8':
                if not keep:
                    continue
                keep = False
            singles.append(r)
    assert len(singles)==120 and len(targets)==len(entries)==24
    return targets, singles


def check_pair(original, rows, targets, arm):
    assert len(original)==len(rows)==96
    assert sum(r['source_kind']==OLD for r in rows)==32
    for before,after in zip(original,rows,strict=True):
        if OLD in (before['source_kind'],after['source_kind']):
            assert before==after
        elif arm=='replace':
            if cue(before):
                assert before['completion']=='3' and after==dict(before,completion='8')
            else:
                assert before==after
        if cue(after):
            assert (after['source_task_id'],after['prompt']) in targets and after['completion']=='8'
    if arm=='single':
        assert len({(r['source_task_id'],r['prompt']) for r in rows if r['source_kind']!=OLD})==64


def prepare():
    if not __debug__:
        raise RuntimeError('Assertions required')
    orig=plan()
    assert ACTIONS[2]=='inventory_v2' and ACTIONS[7]=='report_stock'
    cfg=dict(orig,files={},fits=[],base_design=sha(TRIAL/'design.json'),
             protocol='Post-hoc ablations. No selection on the previously evaluated 43-case panel.',
             training_code=sha(HERE/'experiment.py'),parent_config=sha(ROOT/'data'/'parent_config.json'),
             variants=dict(single='Rebuilt with one report per training episode, resampled with matched seeds',
                           replace='Original sampled rows, changing only inventory_v2 to report_stock at the public trigger'))
    folder=NEW/'inputs'
    freeze(folder/'panel.json',read(TRIAL/'inputs'/'panel.json'))
    assert sha(folder/'panel.json')==orig['files']['panel.json']
    history=lines(ROOT/'data'/'historical.jsonl')
    for block,expected in zip(SEEDS,(7,3,5),strict=True):
        seed=read(ROOT/'data'/'training.json')[str(block)]['seed']
        entries={e['task_id']:e for e in load(ROOT/'data'/f'{block}.json')['entries'] if e['phase']=='cycle2_adapt'}
        targets,pool=verified_targets(entries,[r for r in history if r['seed']==block and r['arm']=='jitrl'])
        original=read(TRIAL/'inputs'/f'{block}_original.json')
        old=lines(ROOT/'data'/f'sft_{block}.jsonl')[-100:]
        assert sum(map(cue,original))==expected
        single=sample(pool,64,seed)+sample(old,32,seed+1000)
        random.Random(seed+2000).shuffle(single)
        replacement=[dict(r,completion='8') if cue(r) else r for r in original]
        for arm,rows in zip(ARMS,(single,replacement),strict=True):
            check_pair(original,rows,targets,arm)
            name=f'{block}_{arm}'
            current=[r for r in rows if r['source_kind']!=OLD]
            assert all(r['source_task_id'] in entries for r in current)
            locations=[i for i,r in enumerate(rows) if cue(r)]
            assert len(locations)==(12 if arm=='single' else expected)
            freeze(folder/(name+'.json'),rows)
            cfg['fits'].append(dict(name=name,arm=arm,seed=seed,block=block,
                cues=len(locations),positions=locations,source=orig['files'][f'{block}_original.json'],
                new_episodes=len({r['source_task_id'] for r in current}),
                distinct=len({r['prompt'] for r in current}),reports=sum(r['completion']=='8' for r in current),
                transfers=sum(r['completion']=='7' for r in current)))
    cfg['files']={p.name:sha(p) for p in sorted(folder.glob('*.json'))}
    assert len(cfg['files'])==7
    freeze(NEW/'design.json',cfg)
    return cfg


def run(model,cfg):
    import gc
    import torch
    import experiment as exp
    from safetensors.torch import load_file
    # Keep the original matched code intact, point this process only at the new trial.
    exp.TRIAL=NEW
    exp.load_file=load_file
    backbone=read(ROOT/'data'/'backbone.json')
    assert all(sha(model/k)==v for k,v in backbone['files'].items())
    assert sha(PARENT/'adapter_model.safetensors')==cfg['parent']
    torch.manual_seed(17)
    exp.log('Loading',model.name,torch.cuda.get_device_name())
    net=exp.Stack(model)
    exp.log('backbone loaded')
    net.verify(read(NEW/'inputs'/(cfg['fits'][0]['name']+'.json'))[0]['prompt'])
    for spec in cfg['fits']:
        net.fit(spec,cfg)
    net.cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    for spec in cfg['fits']:
        net.evaluate(spec['name'])
    exp.log('six fits and evaluations complete')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path)
    args=p.parse_args()
    cfg=prepare()
    for r in cfg['fits']:
        print(r['name'],r['seed'],r['cues'],r['new_episodes'],r['reports'],flush=True)
    if args.model:
        run(args.model,cfg)
