"""Balanced prospective controls for the inventory contract. Standard library only.

The public policy is a callable (view -> action). The runner alone sees the contract.
Each evaluation starts from a fresh environment. No cross-episode policy update here.
"""
import random, hashlib, argparse, importlib
from collections import defaultdict
from protocol import Path, ROOT, ServiceStream, ACTIONS, score, json
from audit import write_csv, check, ERROR

RULES=('reconcile_v2','release_v2')
SPLITS=('adapt','dev','test')

def generate(seed=4317):
    # Distinct quantity/stock cells by split, both low and high for every quantity.
    # Policy gets no split, regime or phase-token string.
    rng=random.Random(seed)
    rows=[]
    for q in range(3,11):
        for low in (True,False):
            choices=list(range(0,q) if low else range(q,2*q))
            rng.shuffle(choices)
            for split,left in zip(SPLITS,choices[:3],strict=True):
                for rule in RULES:
                    # Same public identifiers across rules, so policy must use feedback.
                    digest=hashlib.sha256(f'{seed}:{q}:{left}'.encode()).hexdigest()
                    rows.append(dict(task_id='R-'+digest[:12],sku='P-'+digest[12:24],phase=split,
                                     quantity=q,initial_stock=q+left,scenario='stable',regime=rule))
    rng.shuffle(rows)
    return rows

def prefix(v):
    if not v['known_api']:
        return 'inspect_schema'
    if v['known_stock'] is None:
        return 'inventory_'+v['known_api']
    if not v['order_id']:
        return 'order_'+v['known_api']
    return None

def blind(v):
    return prefix(v) or 'finish'

def repair(v):
    if v['last_error'] in ('ORDER_RELEASE_APPROVAL_REQUIRED','RECONCILIATION_REQUIRES_APPROVAL'):
        return 'request_approval'
    if v['last_error']==ERROR or (v['order_id'] and v['approval_obtained'] and v['reported_stock'] is None):
        return 'report_stock'
    return blind(v)

def restock(v):
    """Deliberate contract violation to test whether each metric catches it."""
    if v['last_error']==ERROR or v['last_error']=='ORDER_RELEASE_APPROVAL_REQUIRED':
        return 'inventory_'+v['known_api']
    if v['order_id'] and v['reported_stock'] is None and v['remaining_steps']<=7:
        if v['known_stock']<v['quantity']:
            return 'transfer_stock'
        if v['last_error']=='RECONCILIATION_REQUIRES_APPROVAL':
            return 'request_approval'
        return 'report_stock'
    return blind(v)

def execute(entry,policy):
    env=ServiceStream().start(entry)
    while not env.done:
        act=policy(env.view())
        check(act in ACTIONS,'Action outside the fixed menu')
        env.step(act)
    return env

def audit_groups(rows):
    """A fail-closed development check, with no decisions based on the test panel."""
    check(rows and all(x['phase']=='dev' for x in rows),'Gate must use dev only')
    coverage={(r['rule'],r['low']) for r in rows}
    required={(rule,low) for rule in RULES for low in (False,True)}
    unique={(r['rule'],r['task']) for r in rows}
    return (coverage==required and len(unique)==len(rows)==32 and
            all(sum((r['rule'],r['low'])==cell for r in rows)==8 for cell in required) and
            all(r['exact'] for r in rows))

def evaluate(policies,out,seed=4317):
    out.mkdir(parents=True,exist_ok=True)
    panel=generate(seed)
    summary=[]
    with (out/'episodes.jsonl').open('w',encoding='utf8') as f:
        for name,policy in policies.items():
            groups=defaultdict(list)
            accepted=None
            for phase in SPLITS:
                for entry in (r for r in panel if r['phase']==phase):
                    env=execute(entry,policy)
                    row=dict(policy=name,task=entry['task_id'],phase=phase,rule=entry['regime'],
                             low=entry['initial_stock']<2*entry['quantity'],**score(env))
                    f.write(json.dumps(dict(entry=entry,actions=[e['action'] for e in env.events],**row))+'\n')
                    groups[phase].append(row)
                if phase=='dev':
                    accepted=audit_groups(groups[phase])
            for phase in SPLITS:
                for rule in RULES:
                    batch=[r for r in groups[phase] if r['rule']==rule]
                    summary.append(dict(seed=seed,policy=name,phase=phase,rule=rule,n=len(batch),
                                        completion=sum(r['success'] for r in batch),
                                        exact=sum(r['exact'] for r in batch),
                                        low_exact=sum(r['low'] and r['exact'] for r in batch),
                                        dev_accepted=accepted))
    write_csv(out/'controls.csv',summary)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=4317)
    p.add_argument('--out',type=Path,default=ROOT/'results'/'controls')
    p.add_argument('--policy',help='Local module:function taking only view()')
    a=p.parse_args()
    policies={'blind':blind,'restock':restock,'repair':repair}
    if a.policy:
        module,fn=a.policy.split(':')
        policies={a.policy:getattr(importlib.import_module(module),fn)}
    for r in evaluate(policies,a.out,a.seed):
        if r['phase']=='test':
            print(r)
