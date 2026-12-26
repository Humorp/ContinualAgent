"""Rebuild audited supervision by enumerating observed action subsequences on training tasks only."""
from itertools import combinations
from collections import Counter, defaultdict
import argparse
from protocol import ROOT, Path, ACTIONS, SEEDS, ServiceStream, load, lines, json, score, observe
from action_prompt import numbered_action_prompt
from audit import ERROR, check, write_csv, summary, pair_result
from challenge import execute, generate

def shorten(entry,actions):
    """Keep the prefix through the first rejected finish. Search the recorded suffix in order."""
    check(entry['phase']=='cycle2_adapt' and entry['task_id'].startswith('train-'),
          'Only training traces may be repaired')
    env=ServiceStream().start(entry)
    for start,a in enumerate(actions,1):
        env.step(a)
        if env.view()['last_error']==ERROR:
            break
    else:
        raise ValueError('No public reconciliation trigger')
    if not env.view()['order_id']:
        raise ValueError('Missing order')
    for size in range(1,len(actions)-start+1):
        for idx in combinations(range(start,len(actions)),size):
            candidate=ServiceStream().start(entry)
            for a in actions[:start]:
                candidate.step(a)
            for i in idx:
                if candidate.done:
                    break
                candidate.step(actions[i])
            if candidate.done and candidate.steps==start+size and score(candidate)['exact']:
                return start,candidate
    raise ValueError('No exact continuation in this trajectory')

def export(entry,actions):
    start,env=shorten(entry,actions)
    demos=[]
    for e in env.events:
        if e['reward']<0 or (e['action']=='inspect_schema' and e['before']['known_api']):
            continue
        prompt=numbered_action_prompt(json.dumps(e['before'],sort_keys=True,ensure_ascii=False),ACTIONS)
        row=dict(prompt=prompt,completion=str(ACTIONS.index(e['action'])+1),
                 source_task_id=entry['task_id'],source_kind='replayed_subsequence')
        demos.extend([row]*(3 if e['action']=='report_stock' else 1))
    return demos,dict(task=entry['task_id'],prefix=start,original=len(actions),
                      suffix=len(env.events)-start,actions=[e['action'] for e in env.events])

def state(row):
    return json.loads(row['prompt'].split('Visible state: ',1)[1].split('\nAvailable actions:',1)[0])

def key(v):
    stock=('unknown' if v['known_stock'] is None else
           'short' if v['known_stock']<v['quantity'] else 'enough')
    return (v['goal'],v['known_api'],stock,v['approval_obtained'],
            bool(v['order_id']),v['reported_stock'] is not None,v['last_error'])

class Tabular:
    """Diagnostic abstraction. No IDs, private rule flags, phase or environment access."""
    def __init__(self,demos):
        self.counts=defaultdict(Counter)
        for row in demos:
            check(row['source_task_id'].startswith('train-cycle2-'),'Only current training examples')
            self.counts[key(state(row))][ACTIONS[int(row['completion'])-1]]+=1
        self.misses=0
    def __call__(self,v):
        counts=self.counts.get(key(v))
        if not counts:
            self.misses+=1
            return 'finish'
        return max(ACTIONS,key=lambda a:counts[a])

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    log=lines(ROOT/'data'/'historical.jsonl')
    all_rows,links,stats=[],[],[]
    for seed in SEEDS:
        tasks=load(ROOT/'data'/f'{seed}.json')['entries']
        train={e['task_id']:e for e in tasks if e['phase']=='cycle2_adapt'}
        history=[r for r in log if r['arm']=='jitrl' and r['seed']==seed]
        check(len(train)==len(history)==24 and {r['task'] for r in history}==train.keys(),'Training coverage')
        old=lines(ROOT/'data'/f'sft_{seed}.jsonl')
        replay=[r for r in old if r['source_kind']=='cycle1_train_replay']
        original=[r for r in old if r['source_kind']=='cycle2_jitrl_only']
        rebuilt,filtered=[],[]
        for r in history:
            e=train[r['task']]
            env=ServiceStream().start(e)
            for a in r['actions']:
                env.step(a)
            if score(env)['exact']:
                filtered.extend(x for x in original if x['source_task_id']==r['task'])
            demos,info=export(e,r['actions'])
            rebuilt.extend(demos)
            links.append(dict(seed=seed,**info))
        (out/f'rebuilt_{seed}.jsonl').write_text(
            ''.join(json.dumps(r)+'\n' for r in rebuilt+replay),encoding='utf8')
        for arm,demos in [('original',original),('filtered',filtered),('rebuilt',rebuilt)]:
            cues=Counter(ACTIONS[int(x['completion'])-1] for x in demos if state(x)['last_error']==ERROR)
            reports=Counter(state(x)['last_error'] for x in demos if x['completion']=='8')
            policy=Tabular(demos)
            stats.append(dict(seed=seed,arm=arm,labels=len(demos),inventory_on_error=cues['inventory_v2'],
                              report_on_error=cues['report_stock'],all_reports=sum(reports.values()),
                              report_on_duplicate=reports['DUPLICATE_ORDER'],state_keys=len(policy.counts)))
            for panel,entries in [('original',[e for e in tasks if e['phase']=='cycle2_final']),
                                  ('balanced',[e for e in generate() if e['phase']=='test'])]:
                for entry in entries:
                    before=policy.misses
                    env=execute(entry,policy)
                    actions=[e['action'] for e in env.events]
                    # Separate diagnostic: fix the observed parent prefix and score a
                    # continuation only if every remaining decision has training support.
                    suffix=ServiceStream().start(entry)
                    for action in ('inspect_schema','inventory_v2','order_v2','finish'):
                        suffix.step(action)
                    supported=True
                    while not suffix.done:
                        if key(suffix.view()) not in policy.counts:
                            supported=False
                            break
                        suffix.step(policy(suffix.view()))
                    row=pair_result(seed,arm,entry,actions)
                    all_rows.append(dict(panel=panel,regime=entry['regime'],misses=policy.misses-before,
                                         supported_exact=supported and score(suffix)['exact'],
                                         actions=' '.join(actions),**row))
    write_csv(out/'labels.csv',stats)
    write_csv(out/'subsequences.csv',links)
    write_csv(out/'tabular.csv',all_rows)
    measures=[]
    for arm,panel,regime in sorted({(r['arm'],r['panel'],r['regime']) for r in all_rows}):
        rows=[r for r in all_rows if (r['arm'],r['panel'],r['regime'])==(arm,panel,regime)]
        measures.append(dict(arm=arm,panel=panel,regime=regime,
                             supported_exact=sum(r['supported_exact'] for r in rows),**summary(rows)))
    write_csv(out/'summary.csv',measures)
    return measures

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results'/'repair')
    for r in run(p.parse_args().out):
        print(r['arm'],r['panel'],r['regime'],r['completed'],r['exact'],'/',r['n'])
