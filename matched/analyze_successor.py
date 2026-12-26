"""Replay six conditions from scores. Only --local reads binary weights."""
import argparse
import hashlib
import json
from functools import lru_cache
from collections import Counter
import analyze
from design import plan, lines
from successor import *
from design import TRIAL
from audit import write_csv
from protocol import replay

OUT=HERE/'recheck'/'six_arm'
ALL=('original','filtered','rebuilt','single','replace')
PHASES=('dev_new','dev_old','test_new','test_old','test_range')


@lru_cache(maxsize=None)
def archive(folder):
    records=lines(folder/'rollouts.jsonl')
    metrics=read(folder/'metrics.json')
    names={m['name'] for m in read(folder/'design.json')['fits']}
    assert set(metrics)==names
    expected=names|({'parent'} if folder==TRIAL else set())
    assert set(x['name'] for x in records)==expected
    assert len(records)==len(expected)*43
    return records,metrics


def checked_baselines():
    for folder,cfg in [(TRIAL,plan()),(NEW,prepare())]:
        for m in cfg['fits']:
            audit(folder,m,cfg)


def audit(folder,spec,cfg):
    # Recorded checks compare metadata. A --local audit requires the actual tensors.
    metrics=None if LOCAL else archive(folder)[1]
    m=fit_record(folder,spec['name'])
    assert all(m[k]==v for k,v in spec.items())
    return analyze.audit_fit(spec,cfg,metrics,folder=folder)


def fit_record(folder,name):
    if LOCAL:
        return read(folder/'fits'/name/'metrics.json')
    return archive(folder)[1][name]


def read_paths(folder,name,panel):
    if LOCAL:
        records=[read(p) for p in sorted((folder/'eval'/name).glob('*.json'))]
    else:
        records=sorted((r for r in archive(folder)[0] if r['name']==name),key=lambda r:r['i'])
    assert len(records)==len(panel)==43
    out=[]
    for i,(r,entry) in enumerate(zip(records,panel,strict=True)):
        digest=hashlib.sha256(json.dumps(r,allow_nan=False).encode('utf8')).hexdigest()
        row=analyze.replay_rollout(r,entry,name,i)
        env=replay(entry,r['actions'])
        if row['exact'] is not None:
            assert score(env)['extra']==r['extra']
        k=next((j for j,t in enumerate(env.events) if t['before']['last_error']==ERROR),None)
        direct=row['first_response']=='report_stock'
        j=k+1 if direct else None
        has_next=direct and j<len(env.events)
        after=r['actions'][j] if has_next else None
        margin=None
        if has_next:
            z=r['scores'][j]
            margin=z[8]-max(z[:8])
        row.update(index=i,record_sha256=digest,direct=direct,after=after,
                   transfer_attempts=sum(x['action']=='transfer_stock' for x in env.events),
                   transfer_rejected=sum(x['action']=='transfer_stock' and
                                         x['after']['last_error']=='TRANSFER_NOT_NEEDED' for x in env.events),
                   immediately_finished=after=='finish',finish_margin=margin,
                   remaining=env.events[j]['before']['remaining_steps'] if has_next else None,
                   final_stock=env.actual_stock)
        out.append(row)
    return out


def inspect_fit(spec,cfg):
    result=audit(FOLLOW,spec,cfg)
    block=spec['block']
    new=fit_record(FOLLOW,spec['name'])
    old=fit_record(NEW,f'{block}_replace')
    assert all(new[k]==v for k,v in spec.items())
    assert old['input_sha256']==spec['previous_input'] and old['parent']==new['parent']
    assert old['seed']==new['seed']
    i=min(spec['finish_positions'])
    first=next((j for j,(a,b) in enumerate(zip(old['losses'],new['losses'],strict=True)) if a!=b),None)
    result.update(first_change=i+1,first_loss_diff=None if first is None else first+1,
                  identical_prefix=old['losses'][:i]==new['losses'][:i],input_sha256=new['input_sha256'])
    return result


def compare():
    if not __debug__:
        raise ValueError('Run without -O')
    cfg=design()
    checked_baselines()
    panel=read(FOLLOW/'inputs'/'panel.json')
    fits=[inspect_fit(m,cfg) for m in cfg['fits']]
    hashes={fit_record(d,x['name'])['sha256'] for d in (TRIAL,NEW) for x in read(d/'design.json')['fits']}
    assert len(hashes|{r['adapter'] for r in fits})==18
    all_specs=[('parent','parent',TRIAL)]
    groups=[*ALL,'successor']
    for arm in groups:
        d=FOLLOW if arm=='successor' else NEW if arm in ('single','replace') else TRIAL
        all_specs.extend((f'{block}_{arm}',arm,d) for block in SEEDS)
    metrics=[]
    tables={}
    stats=[]
    errors=[]
    for name,arm,d in all_specs:
        rows=read_paths(d,name,panel)
        tables[name]=rows
        m=analyze.measure(rows,tables['parent'])
        for phase in ('test_new','test_range','dev_new'):
            group=[r for r in rows if r['phase']==phase]
            m[phase+'_finish_next']=sum(r['immediately_finished'] for r in group)
            m[phase+'_order_next']=sum(r['after']=='order_v2' for r in group)
            m[phase+'_transfer_next']=sum(r['after']=='transfer_stock' for r in group)
            for key in ('transfer_attempts','transfer_rejected'):
                m[phase+'_'+key]=sum(r[key] for r in group)
            m[phase+'_exact_in_six']=sum(r['exact'] and r['calls']<=6 for r in group)
        metrics.append(dict(name=name,arm=arm,**m))
        errors.extend(r for r in rows if not r['success'] or r['exact'] is False)
    for arm in ('parent',*groups):
        group=[m for m in metrics if m['arm']==arm]
        summed={k:sum(m[k] for m in group) for k in group[0] if k not in ('arm','name')}
        stats.append(dict(arm=arm,n_models=len(group),**summed,
                     mean_calls=summed['test_new_calls']/summed['test_new_n']))
    changes=[]
    pairs=[]
    for other in ('replace','single','rebuilt','original','filtered'):
        for block in SEEDS:
            old=tables[f'{block}_{other}']
            new=tables[f'{block}_successor']
            for phase in PHASES:
                key='success' if phase.endswith('old') else 'exact'
                counts=Counter()
                for a,b in zip(old,new,strict=True):
                    assert a['task']==b['task'] and a['phase']==b['phase']
                    if a['phase']!=phase:
                        continue
                    counts[a[key],b[key]]+=1
                    if a[key]!=b[key] or other=='replace':
                        changes.append(dict(block=block,reference=other,task=a['task'],phase=phase,
                            quantity=a['quantity'],stock=a['stock'],low=a['low'],ref_correct=a[key],
                            new_correct=b[key],change=int(b[key])-int(a[key]),calls_delta=b['calls']-a['calls'],
                            ref_next=a['after'],new_next=b['after'],ref_margin=a['finish_margin'],
                            new_margin=b['finish_margin'],ref_actions=a['action_path'],new_actions=b['action_path']))
                pairs.append(dict(reference=other,block=block,phase=phase,gain=counts[False,True],
                    loss=counts[True,False],both_ok=counts[True,True],both_failed=counts[False,False]))
    episodes=[r for rows in tables.values() for r in rows]
    assert len(episodes)==817 and len(metrics)==19
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rows in [('summary',stats),('measurements',metrics),('successor_fits',fits),
                      ('paired',pairs),('changes',changes),('episodes',episodes),('failures',errors)]:
        write_csv(OUT/(name+'.csv'),rows)
    print('19 policies, 817 rollouts verified')
    for m in metrics[-3:]+stats[-1:]:
        print(m.get('name',m['arm']),{k:m[k] for k in ('test_new_ok','test_new_exact',
             'test_new_low_exact','test_old_retained','test_range_exact','test_new_finish_next',
             'test_new_direct','test_new_calls','gate','audit')})


LOCAL=False

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true',help='Require all local binary weights and local scores')
    LOCAL=parser.parse_args().local
    if LOCAL:
        OUT=HERE/'local_report'/'six_arm'
        print('Checking local checkpoints and evaluations.')
    else:
        print('Replaying archived scores. Adapter binaries are excluded.')
    compare()
