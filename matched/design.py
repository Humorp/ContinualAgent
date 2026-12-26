"""Lock the prospective 3x3 comparison before fitting any adapter."""
from pathlib import Path
import sys,random,hashlib,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from protocol import ROOT,SEEDS,sha,load,lines,read,ServiceStream,ACTIONS,score,observe
from challenge import execute,repair
from action_prompt import numbered_action_prompt

ARMS=('original','filtered','rebuilt')
TRIAL=HERE/'trial'
PARENT=ROOT/'adapters'/'parent'
RULES=[('legacy_v1','stable'),('legacy_v1','stock_report'),('legacy_v1','approval_gate'),
       ('drift_v1','stock_drift'),('drift_v2','stock_drift')]

def freeze(path,x):
    out=json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if path.exists():
        if path.read_text(encoding='utf8')!=out:
            raise ValueError('Frozen input differs: '+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(out,encoding='utf8',newline='\n')

def make_panel():
    rng=random.Random(761452)
    cases=[]
    def append(split,regime,scenario,q,stock):
        name=hashlib.sha256(f'prospective-761452-{len(cases)}'.encode()).hexdigest()
        cases.append(dict(phase=split,regime=regime,scenario=scenario,task_id='T-'+name[:12],
                          sku='P-'+name[12:24],quantity=q,initial_stock=stock))
    for q in range(5,11):
        for lo in (True,False):
            left=list(range(q) if lo else range(q,2*q))
            rng.shuffle(left)
            if q<=8:
                append('dev_new','reconcile_v2','stable',q,q+left[0])
            append('test_new','reconcile_v2','stable',q,q+left[1])
    for q in range(1,5):
        for left in (0,q):
            append('test_range','reconcile_v2','stable',q,q+left)
    for regime,scenario in RULES:
        for split,q in [('dev_old',2),('test_old',1),('test_old',4)]:
            append(split,regime,scenario,q,q+rng.randint(1,3))
    for e in cases:
        if e['regime']=='reconcile_v2':
            assert score(execute(e,repair))['exact']
    assert len({e['task_id'] for e in cases})==len(cases)==43
    assert len({(e['quantity'],e['initial_stock']) for e in cases if e['regime']=='reconcile_v2'})==28
    return sorted(cases,key=lambda x:x['phase'])

def sample(pool,n,seed):
    order=list(pool)
    rng=random.Random(seed)
    batch=[]
    while len(batch)<n:
        rng.shuffle(order)
        batch.extend(order)
    return batch[:n]

def plan():
    parent=read(ROOT/'data'/'adapters.json')['parent']
    weights=PARENT/'adapter_model.safetensors'
    if weights.exists() and sha(weights)!=parent:
        raise ValueError('Parent checkpoint mismatch')
    if weights.exists() and sha(PARENT/'adapter_config.json')!=sha(ROOT/'data'/'parent_config.json'):
        raise ValueError('Parent configuration mismatch')
    cfg={'parent':parent,'lr':1e-4,'updates':24,'new_per_fit':64,'replay_per_fit':32,'accumulation':4,
         'optimizer':'AdamW clip 1.0','panel_seed':761452,'gate':'8/8 stock-exact dev_new and retain every parent success on dev_old; at least one parent success required',
         'audit':'12/12 stock-exact test_new and retain every parent success on test_old. test_range descriptive only.',
         'success':'original simulator completion; stock-exact requires S_end=S_initial-q on reconciliation only',
         'selection':'single final checkpoint per arm and block. No learning or external controls during evaluation.',
         'files':{},'fits':[]}
    folder=TRIAL/'inputs'
    freeze(folder/'panel.json',make_panel())
    for seed in SEEDS:
        info=read(ROOT/'data'/'training.json')[str(seed)]
        old=lines(ROOT/'data'/f'sft_{seed}.jsonl')[-100:]
        assert all(r['source_kind']=='cycle1_train_replay' for r in old)
        allowed={e['task_id'] for e in load(ROOT/'data'/f'{seed}.json')['entries'] if e['phase']=='cycle2_adapt'}
        for arm,file in zip(ARMS,[ROOT/'data'/f'sft_{seed}.jsonl',
              ROOT/'results'/'reproduced'/f'filtered_{seed}.jsonl',
              ROOT/'results'/'reproduced'/'repair'/f'rebuilt_{seed}.jsonl']):
            rows=lines(file)
            assert rows[-100:]==old and all(x['source_task_id'] in allowed for x in rows[:-100])
            new=sample(rows[:-100],64,info['seed'])
            fit=new+sample(old,32,info['seed']+1000)
            random.Random(info['seed']+2000).shuffle(fit)
            name=f'{seed}_{arm}'
            freeze(folder/(name+'.json'),fit)
            cfg['fits'].append(dict(name=name,arm=arm,seed=info['seed'],pool=len(rows)-100,
                 new_episodes=len({r['source_task_id'] for r in new}),distinct=len({r['prompt'] for r in new}),
                 transfers=sum(r['completion']=='7' for r in new)))
    for f in sorted(folder.glob('*.json')):
        cfg['files'][f.name]=sha(f)
    freeze(TRIAL/'design.json',cfg)
    return cfg

if __name__=='__main__':
    print(json.dumps(plan()['fits'],indent=1))
