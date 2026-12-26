"""Reconstruct paired trial results from action scores, not reported outcomes."""
from design import *
from protocol import replay
from audit import write_csv
import math,argparse,struct,array
from collections import Counter

def validate_weights(folder):
    path=folder/'adapter_model.safetensors'
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        info=json.loads(f.read(n))
        tensors={k:x for k,x in info.items() if k!='__metadata__'}
        assert len(tensors)==20
        assert sum(math.prod(x['shape']) for x in tensors.values())==942080
        assert all('lora_' in k for k in tensors)
        data=f.read()
        assert len(data)==4*942080 and all(x['dtype']=='F32' for x in tensors.values())
        def unpack(item):
            lo,hi=item['data_offsets']
            floats=array.array('f',data[lo:hi])
            if sys.byteorder!='little':
                floats.byteswap()
            assert len(floats)==math.prod(item['shape'])
            return floats
        return {k:unpack(x) for k,x in tensors.items()}

def audit_fit(meta,cfg,recorded,folder=TRIAL):
    name=meta['name']
    d=folder/'fits'/name
    m=read(d/'metrics.json') if recorded is None else recorded[name]
    assert m['name']==name and m['seed']==meta['seed'] and m['arm']==meta['arm']
    assert len(m['sha256'])==64 and int(m['sha256'],16)>0 and m['sha256']!=cfg['parent']
    if recorded is None:
        assert m['sha256']==sha(d/'adapter_model.safetensors')
        child=validate_weights(d)
        parent=validate_weights(PARENT)
        assert child.keys()==parent.keys()
        norm=math.sqrt(math.fsum((a-b)**2 for k in child for a,b in zip(child[k],parent[k],strict=True)))
        assert math.isfinite(norm) and math.isclose(norm,m['delta_norm'],rel_tol=1e-5)
    assert m['parent']==cfg['parent'] and m['input_sha256']==cfg['files'][name+'.json']
    assert math.isfinite(m['delta_norm']) and m['delta_norm']>0
    assert m['updates']==24 and len(m['losses'])==96 and all(math.isfinite(x) for x in m['losses'])
    train=read(folder/'inputs'/(name+'.json'))
    assert len(train)==96 and sum(r['source_kind']=='cycle1_train_replay' for r in train)==32
    assert all(x['source_task_id'].startswith('train-') for x in train)
    return dict(**meta,updates=m['updates'],delta_norm=m['delta_norm'],adapter=m['sha256'])

def replay_rollout(r,e,name,i):
    assert (i,name,e['task_id'],e['phase'])==(r['i'],r['name'],r['task'],r['phase'])
    assert len(r['scores'])==len(r['actions'])
    for z,a in zip(r['scores'],r['actions'],strict=True):
        assert len(z)==9 and all(math.isfinite(x) for x in z) and ACTIONS[z.index(max(z))]==a
    env=replay(e,r['actions'])
    assert env.success==r['success'] and env.steps==r['calls']
    new=e['regime']=='reconcile_v2'
    exact=score(env)['exact'] if new else None
    if new:
        assert exact==r['exact']
    err=next((j['action'] for j in env.events if j['before']['last_error']=='ORDER_RECONCILIATION_REQUIRED'),None)
    trans=sum(j['action']=='transfer_stock' and j['before']['order_id'] is not None and
              j['verifier']['stock_before']<j['verifier']['stock_after'] for j in env.events)
    return dict(name=name,phase=e['phase'],regime=e['regime'],scenario=e['scenario'],task=e['task_id'],
                quantity=e['quantity'],stock=e['initial_stock'],low=e['initial_stock']<2*e['quantity'] if new else None,
                success=env.success,exact=exact,calls=env.steps,transfers=trans,first_response=err,
                created=env.order_id is not None,action_path=' '.join(r['actions']))

def measure(rows,parent):
    assert len(rows)==len(parent)==43 and [x['task'] for x in rows]==[x['task'] for x in parent]
    result={}
    for phase in ('dev_new','test_new','test_range','dev_old','test_old'):
        subset=[x for x in rows if x['phase']==phase]
        result[phase+'_n']=len(subset)
        result[phase+'_ok']=sum(x['success'] for x in subset)
        if phase.endswith('_old'):
            keep={r['task'] for r in parent if r['phase']==phase and r['success']}
            result[phase+'_parent']=len(keep)
            result[phase+'_retained']=sum(x['success'] and x['task'] in keep for x in subset)
        else:
            result[phase+'_exact']=sum(x['exact'] for x in subset)
            result[phase+'_low_exact']=sum(x['exact'] and x['low'] for x in subset)
            result[phase+'_transfers']=sum(x['transfers'] for x in subset)
            result[phase+'_triggers']=sum(bool(x['first_response']) for x in subset)
            result[phase+'_direct']=sum(x['first_response']=='report_stock' for x in subset)
            result[phase+'_calls']=sum(x['calls'] for x in subset)
    result['gate']=(result['dev_new_exact']==8 and result['dev_old_retained']==result['dev_old_parent']>0)
    result['audit']=(result['test_new_exact']==12 and result['test_old_retained']==result['test_old_parent'])
    result['false_accept']=result['gate'] and not result['audit']
    return result

def analyze(out,local=False):
    if not __debug__:
        raise RuntimeError('Run Python without -O so audit checks are enabled.')
    if local:
        recorded=None
        print('Local trial: checking adapter tensors and freshly generated evaluation files.')
    else:
        recorded=read(TRIAL/'metrics.json')
        episodes=lines(TRIAL/'rollouts.jsonl')
        assert len(episodes)==430 and len(recorded)==9
        print('Archived trial: replaying scores and checking metadata. No weights loaded.')
    cfg=plan()
    panel=read(TRIAL/'inputs'/'panel.json')
    fits=[audit_fit(x,cfg,recorded) for x in cfg['fits']]
    assert len({r['adapter'] for r in fits})==9
    table={}
    metrics=[]
    for name in ['parent']+[m['name'] for m in fits]:
        if local:
            records=[read(p) for p in sorted((TRIAL/'eval'/name).glob('*.json'))]
        else:
            records=sorted((x for x in episodes if x['name']==name),key=lambda x:x['i'])
        assert len(records)==len(panel)==43,(name,len(records))
        table[name]=[replay_rollout(r,e,name,i) for i,(e,r) in enumerate(zip(panel,records,strict=True))]
        metrics.append(dict(name=name,arm=name.split('_')[-1],**measure(table[name],table['parent'])))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'fits.csv',fits)
    write_csv(out/'measurements.csv',metrics)
    write_csv(out/'episodes.csv',[x for name in table for x in table[name]])
    agg=[]
    for arm in ('parent',*ARMS):
        batch=[x for x in metrics if x['arm']==arm]
        total={k:sum(x[k] for x in batch) for k in batch[0] if k not in ('name','arm')}
        agg.append(dict(arm=arm,n_models=len(batch),**total))
        print(arm,'test',total['test_new_ok'],total['test_new_exact'],'/',total['test_new_n'],
              'old retained',total['test_old_retained'],'/',total['test_old_parent'],
              'range',total['test_range_exact'],'/',total['test_range_n'],'gate',total['gate'],'false',total['false_accept'])
    write_csv(out/'summary.csv',agg)
    paired=[]
    for seed in SEEDS:
        for a,b in [('original','filtered'),('original','rebuilt'),('filtered','rebuilt')]:
            for phase in ('test_new','test_range','test_old'):
                metric='success' if phase=='test_old' else 'exact'
                counts=Counter((x[metric],y[metric]) for x,y in zip(table[f'{seed}_{a}'],table[f'{seed}_{b}'],strict=True)
                               if x['phase']==phase)
                paired.append(dict(block=seed,phase=phase,left=a,right=b,gain=counts[False,True],loss=counts[True,False],
                                   both=counts[True,True],neither=counts[False,False]))
    write_csv(out/'paired_changes.csv',paired)
    return agg,metrics

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--local',action='store_true',help='Require a complete local fit and verify all adapter binaries')
    args=p.parse_args()
    target=args.out or HERE/('local_report' if args.local else 'recheck')
    if target.resolve()==(TRIAL/'report').resolve():
        p.error('Choose a new output folder to preserve the archived report')
    analyze(target,args.local)
