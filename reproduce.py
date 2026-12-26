"""Recreate all tabulations on CPU. Does not load model weights or write into data/."""
import argparse, csv
from collections import Counter
from protocol import ROOT, SEEDS, VIEWS, Path, read, lines, load, json, sha
from audit import historical, factorial, check, write_csv
from challenge import evaluate, blind, repair, restock
from repair import run
from pilot import report

def details(out):
    def records(name):
        with (out/name).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    rows=records('historical.csv')
    per=[]
    for seed in SEEDS:
        tasks=load(ROOT/'data'/f'{seed}.json')['entries']
        fit={(e['quantity'],e['initial_stock']) for e in tasks if e['phase']=='cycle2_adapt'}
        overlap=sum((e['quantity'],e['initial_stock']) in fit for e in tasks if e['phase']=='cycle2_final')
        for arm in sorted({r['arm'] for r in rows}):
            batch=[r for r in rows if r['seed']==str(seed) and r['arm']==arm]
            per.append(dict(seed=seed,arm=arm,n=len(batch),numeric_overlap_final=overlap,
                            success=sum(r['success']=='True' for r in batch),
                            exact=sum(r['exact']=='True' for r in batch),
                            calls=sum(int(r['calls']) for r in batch)))
    write_csv(out/'by_block.csv',per)
    pairs=records('paired.csv')
    effects=[]
    for arm in ('parent','child'):
        for before,after in [('original','order'),('original','sku'),('original','both'),
                             ('sku','both'),('order','both')]:
            for metric in ('success','exact'):
                views={v:{(r['seed'],r['i']):r[metric]=='True' for r in pairs if
                          r['view']==v and r['arm']==arm} for v in (before,after)}
                a,b=views[before],views[after]
                check(len(a)==36 and a.keys()==b.keys(),'Unpaired input')
                c=Counter((a[k],b[k]) for k in a)
                effects.append(dict(arm=arm,metric=metric,before=before,after=after,
                                    gains=c[False,True],losses=c[True,False],
                                    both_pass=c[True,True],both_fail=c[False,False]))
    write_csv(out/'flips.csv',effects)

def rebuild(out,paired):
    out.mkdir(parents=True,exist_ok=True)
    cfg=read(paired/'config.json')
    for name,h in cfg['scripts'].items():
        script=ROOT/name if (ROOT/name).exists() else ROOT/'engine'/name
        check(sha(script)==h,'Changed evaluation script '+name)
    check(cfg['adapters']==read(ROOT/'data'/'adapters.json'),'Adapter manifest mismatch')
    verified=0
    for name,h in cfg['adapters'].items():
        path=ROOT/'adapters'/name/'adapter_model.safetensors'
        if path.is_file():
            check(sha(path)==h,'Changed adapter '+name)
            verified+=1
    print(f'Paired replay uses recorded scores. Local adapter binaries verified: {verified}/{len(cfg["adapters"])}')
    result=historical(out)
    result.update(factorial(paired,out))
    result['pilot']=report()
    result['controls']=evaluate({'blind':blind,'restock':restock,'repair':repair},out/'controls')
    result['imitation']=run(out/'repair')
    details(out)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Historical: controller',result['historical']['jitrl'])
    print('Paired: original, order only, SKU only, both')
    for r in result['factorial']:
        print(r['arm'],r['view'],r['completed'],r['exact'],'/',r['n'])
    print('Historical agreement',result['overlap'])
    print('Tables saved to',out)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results'/'reproduced')
    p.add_argument('--paired',type=Path,default=ROOT/'results'/'paired')
    args=p.parse_args()
    rebuild(args.out,args.paired)
