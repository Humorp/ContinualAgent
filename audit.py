"""CPU-only audit of retired memory, terminal inventory and the original SFT labels."""
from collections import Counter, defaultdict
import csv, argparse
from protocol import (ROOT, Path, SEEDS, VIEWS, ACTIONS, cases, read, lines, load, sha, replay,
                      score, ServiceStream, observe, json)
from action_prompt import numbered_action_prompt

DATA = ROOT/'data'
ADAPT = ('baseline','exploration','jitrl')
FINAL = ('parent_final','parent_memory_final','child_final','opaque_final','child_memory_final')
DEV = ('parent_dev','parent_memory_dev','child_dev','child_old_dev')
ERROR = 'ORDER_RECONCILIATION_REQUIRED'

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def gate(parent, teacher, child, old, metric='success'):
    """Original itemwise gate with an optional replacement criterion on new tasks."""
    for group in (parent,teacher,child,old):
        check(len(group)==8 and len({r['task'] for r in group})==8, 'Need eight unique dev cases')
    check(all(r['phase']=='cycle2_dev' for arm in (parent,teacher,child) for r in arm)
          and all(r['phase']=='dev' for r in old), 'Non-development row in gate')
    check(len({r['seed'] for arm in (parent,teacher,child,old) for r in arm})==1,'Mixed blocks')
    for p,t,c in zip(parent,teacher,child,strict=True):
        check(p['task']==t['task']==c['task'],'Development schedules differ')
    pc,tc,cc=[sum(r[metric] for r in arm) for arm in (parent,teacher,child)]
    return (cc>=max(7,pc,tc) and all(r['success'] for r in old) and
            all(not t[metric] or c[metric] for t,c in zip(teacher,child,strict=True)))

def feedback(entry,actions):
    """Replay a frozen prefix, stop at the public error and take over until terminal."""
    env=ServiceStream().start(entry)
    for action in actions:
        env.step(action)
        if env.done:
            break
        if env.view()['last_error']==ERROR:
            env.step('report_stock')
            if not env.done:
                env.step('finish')
            return env
    return None

def pair_result(seed,arm,entry,actions):
    env=replay(entry,actions)
    info=score(env)
    low=entry['initial_stock']<2*entry['quantity']
    transferred=sum(e['action']=='transfer_stock' and
                    e['verifier']['stock_after']>e['verifier']['stock_before'] for e in env.events)
    retry=any(e['action'].startswith('order_') and e['before']['order_id'] is not None
              for e in env.events)
    return dict(seed=seed,arm=arm,task=entry['task_id'],phase=entry['phase'],
                q=entry['quantity'],stock=entry['initial_stock'],low=low,
                transfers=transferred,retry=retry,**info)

def summary(rows):
    n=len(rows)
    return dict(n=n,completed=sum(r['success'] for r in rows),exact=sum(r['exact'] for r in rows),
                low=sum(r['low'] for r in rows),low_exact=sum(r['low'] and r['exact'] for r in rows),
                extra=sum(r['success'] and r['extra']>0 for r in rows),
                retry_success=sum(r['success'] and r['retry'] for r in rows),
                mean_calls=round(sum(r['calls'] for r in rows)/n,3))

def training_audit(seed,specs,teacher,info,out):
    """Link each positive to a replayed event. Filter *whole* invalid episodes."""
    fp=DATA/f'sft_{seed}.jsonl'
    check(sha(fp)==info['data_sha256'],'Unexpected SFT hash')
    positives={}
    valid=set()
    for record in teacher:
        entry=specs[record['task']]
        check(entry['phase']=='cycle2_adapt','Nontraining episode')
        env=replay(entry,record['actions'])
        if score(env)['exact']:
            valid.add(entry['task_id'])
        for ev in env.events:
            prompt=numbered_action_prompt(json.dumps(ev['before'],ensure_ascii=False,sort_keys=True),ACTIONS)
            positives[entry['task_id'],prompt,str(ACTIONS.index(ev['action'])+1)]=ev
    kept=[]
    n_new=n_transfer=n_bad=n_old=0
    for item in lines(fp):
        key=item['source_task_id']
        if item['source_kind']=='cycle1_train_replay':
            check(key.startswith('train-') and not key.startswith('train-cycle2-'),'Replay leakage')
            n_old+=1
            kept.append(item)
            continue
        check(item['source_kind']=='cycle2_jitrl_only','Unknown label provenance')
        ev=positives[key,item['prompt'],item['completion']]
        check(ev['reward']>=0,'Negative step exported')
        n_new+=1
        if ev['action']=='transfer_stock':
            check(ev['before']['order_id'] and ev['verifier']['stock_after']>ev['verifier']['stock_before'],
                  'Not a post-order transfer')
            n_transfer+=1
        if key in valid:
            kept.append(item)
        else:
            n_bad+=1
    check(n_old==100 and n_new+n_old==info['examples'],'Training size mismatch')
    (out/f'filtered_{seed}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in kept),encoding='utf8')
    return dict(seed=seed,new_labels=n_new,replay=n_old,post_order_transfers=n_transfer,
                labels_from_inexact=n_bad,exact_episodes=len(valid),filtered_new=len(kept)-n_old,
                filtered_low=sum(specs[k]['initial_stock']<2*specs[k]['quantity'] for k in valid))

def historical(out):
    training=read(DATA/'training.json')
    raw=lines(DATA/'historical.jsonl')
    rows, gates, labels, regression = [],[],[],[]
    check({r['seed'] for r in raw}==set(SEEDS),'Incorrect seeds')
    for seed in SEEDS:
        info=training[str(seed)]
        blocks={a:[r for r in raw if r['seed']==seed and r['arm']==a] for a in ADAPT+DEV+FINAL}
        check(sum(map(len,blocks.values()))==len([r for r in raw if r['seed']==seed]),'Unexpected arm')
        spec=load(DATA/f'{seed}.json')['entries']
        by_arm=defaultdict(list)
        for arm,block in blocks.items():
            source=(load(DATA/'legacy.json')['entries'] if arm=='child_old_dev' else
                    load(DATA/f'{seed}_opaque.json')['entries'] if arm=='opaque_final' else spec)
            phases=(['cycle2_adapt'] if arm in ADAPT else
                    ['cycle2_final','cycle1_revisit','legacy_revisit'] if arm in FINAL else
                    ['dev'] if arm=='child_old_dev' else ['cycle2_dev'])
            chosen=[e for e in source if e['phase'] in phases]
            for e,r in zip(chosen,block,strict=True):
                check(e['task_id']==r['task'] and e['phase']==r['phase'],'Schedule mismatch')
                env=replay(e,r['actions'])
                check(r['success']==env.success,'Outcome mismatch')
                if r['phase'].startswith('cycle2_'):
                    rec=pair_result(seed,arm,e,r['actions'])
                    rows.append(rec)
                    by_arm[arm].append(rec)
                    if arm=='parent_final':
                        intervention=feedback(e,r['actions'])
                        check(intervention is not None,'Missing trigger in frozen parent')
                        rows.append(pair_result(seed,'scripted_suffix',e,
                                                [x['action'] for x in intervention.events]))
                else:
                    by_arm[arm].append(r)
                    regression.append(dict(seed=seed,arm=arm,regime=e['regime'],task=r['task'],success=env.success))
        args=[by_arm[a] for a in DEV]
        accepted=gate(*args)
        check(accepted==info['approved'],'Historical gate mismatch')
        test=[r for r in rows if r['arm']=='child_final' and r['seed']==seed]
        old=[r for r in regression if r['arm']=='child_final' and r['seed']==seed]
        check(len(test)==12 and len(old)==24,'Wrong audit panel')
        gates.append(dict(seed=seed,dev=sum(x['success'] for x in args[2]),
                          dev_exact=sum(x['exact'] for x in args[2]),
                          old_dev=sum(x['success'] for x in args[3]),accepted=accepted,
                          exact_accepted=gate(*args,metric='exact'),
                          test=sum(x['success'] for x in test),old=sum(x['success'] for x in old),
                          fail_audit=sum(x['success'] for x in test)<11 or not all(x['success'] for x in old)))
        labels.append(training_audit(seed,{e['task_id']:e for e in spec},blocks['jitrl'],info,out))
    write_csv(out/'historical.csv',rows)
    write_csv(out/'retention.csv',regression)
    write_csv(out/'gate.csv',gates)
    write_csv(out/'training.csv',labels)
    totals={a:summary([r for r in rows if r['arm']==a]) for a in dict.fromkeys(r['arm'] for r in rows)}
    return dict(historical=totals,gates=gates,training=labels)

def factorial(folder,out):
    import math
    cfg=read(folder/'config.json')
    check(cfg['adapters']==read(DATA/'adapters.json'),'Paired adapter mismatch')
    for name,digest in cfg['cases'].items():
        check(sha(DATA/name)==digest,'Paired case hash mismatch')
    history={(r['seed'],r['arm'],r['task']):r for r in lines(DATA/'historical.jsonl')}
    pairs,matched,actions_match,outcomes_match=[],0,0,0
    for seed in SEEDS:
        entries=cases(seed)
        for role in ('parent',str(seed)):
            seen=set()
            for r in lines(folder/f'{role}_{seed}.jsonl'):
                k=r['i'],r['view']
                check(r['role']==role and r['seed']==seed and k not in seen,'Repeated or foreign row')
                seen.add(k)
                for a,scores in zip(r['actions'],r['logits'],strict=True):
                    check(len(scores)==9 and all(map(math.isfinite,scores)) and
                          ACTIONS[scores.index(max(scores))]==a,'Invalid greedy action')
                arm='parent' if role=='parent' else 'child'
                e=entries[k]
                rec=pair_result(seed,arm,e,r['actions'])
                check(rec['success']==r['success'],'Paired replay mismatch')
                pairs.append(dict(i=k[0],view=k[1],**rec))
                if k[1]=='original' or (k[1]=='both' and arm=='child'):
                    label=arm+'_final' if k[1]=='original' else 'opaque_final'
                    old=history[seed,label,e['task_id']]
                    matched+=1
                    outcomes_match+=int(old['success']==r['success'])
                    actions_match+=int(old['actions']==r['actions'])
            check(seen==entries.keys(),'Incomplete factorial panel')
    pairs.sort(key=lambda x:(x['seed'],x['arm'],x['i'],x['view']))
    write_csv(out/'paired.csv',pairs)
    aggregates=[]
    for arm in ('parent','child'):
        for view in VIEWS:
            for seed in (0,*SEEDS):
                batch=[r for r in pairs if r['arm']==arm and r['view']==view and (not seed or r['seed']==seed)]
                aggregates.append(dict(arm=arm,view=view,seed=seed,**summary(batch)))
    write_csv(out/'factorial.csv',aggregates)
    return dict(factorial=[x for x in aggregates if not x['seed']],
                overlap=dict(n=matched,same_actions=actions_match,same_outcome=outcomes_match))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired',type=Path,default=ROOT/'results'/'paired')
    p.add_argument('--out',type=Path,default=ROOT/'results'/'audit')
    p.add_argument('--history-only',action='store_true')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    results=historical(a.out)
    if not a.history_only:
        results.update(factorial(a.paired,a.out))
    dest=a.out/('history.json' if a.history_only else 'summary.json')
    dest.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    print(dest)
    for name,row in results['historical'].items():
        print(name,row['completed'],row['exact'],'/',row['n'])
    for r in results.get('factorial',[]):
        print(r['arm'],r['view'],r['completed'],r['exact'],'/',r['n'])

if __name__=='__main__':
    main()
