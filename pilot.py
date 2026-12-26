"""Keep both exploratory panels separate from the later fixed-protocol runs."""
from protocol import ROOT, Path, read, sha, load, replay, lines, json
from audit import check, summary, pair_result
import argparse

def extract(project):
    pilots=project/'runs'/'second_cycle_27b_20261105'
    rows=[]
    for label,folder,manifest in [
        ('initial',pilots/'child_final','second_cycle_20261105.json'),
        ('additional',pilots/'fresh_holdout'/'child','second_cycle_fresh_20261105.json')]:
        tasks=load(project/'benchmark'/manifest)
        cfg=read(folder/'run_config.json')
        check(cfg['agent']=='baseline' and not cfg['learn_phases'] and not cfg['memory_seed'] and
              cfg['manifest_sha256']==tasks['sha256'],'Pilot configuration mismatch')
        saved=folder/'episodes.jsonl'
        entries=[e for e in tasks['entries'] if e['phase'] in cfg['phases']]
        for entry,log in zip(entries,lines(saved),strict=True):
            actions=[r['action'] for r in log['decisions']]
            check(replay(entry,actions).events==log['audit'] and entry['task_id']==log['task_id'],
                  'Pilot replay mismatch')
            if entry['phase']=='cycle2_final':
                rows.append(dict(panel=label,seed=tasks['seed'],entry=entry,actions=actions,
                                 success=log['success'],source=sha(saved)))
    (ROOT/'data'/'pilot.json').write_text(json.dumps(rows,indent=2),encoding='utf8')

def report():
    rows=read(ROOT/'data'/'pilot.json')
    results={}
    for label in ('initial','additional'):
        panel=[r for r in rows if r['panel']==label]
        check(len(panel)==12 and len({r['entry']['task_id'] for r in panel})==12,'Pilot count')
        records=[]
        for r in panel:
            rec=pair_result(r['seed'],label,r['entry'],r['actions'])
            check(rec['success']==r['success'],'Pilot score mismatch')
            records.append(rec)
        results[label]=summary(records)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--import-project',type=Path)
    arg=p.parse_args()
    if arg.import_project:
        extract(arg.import_project)
    print(report())
