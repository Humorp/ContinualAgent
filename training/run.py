"""Generate adaptation traces or refit a child from a frozen parent. Use a fresh output path."""
from pathlib import Path
import argparse,json,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
sys.path.insert(0,str(ROOT))
from protocol import SEEDS,read,sha,lines,load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['acquire','fit','validate'])
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',choices=('original','filtered','rebuilt'),default='original')
    p.add_argument('--child',type=Path,help='Adapter folder for validate')
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error('Output must be empty. Existing results are never overwritten.')
    seed=str(a.seed)
    parent=ROOT/'adapters'/'parent'
    if sha(parent/'adapter_model.safetensors')!=read(ROOT/'data'/'adapters.json')['parent']:
        raise ValueError('Parent checkpoint mismatch')
    info=read(ROOT/'data'/'training.json')[seed]
    manifest=ROOT/'data'/f'{seed}.json'
    if a.stage=='fit':
        from train_sft_27b import train
        paths={'original':ROOT/'data'/f'sft_{seed}.jsonl',
               'filtered':ROOT/'results'/'reproduced'/f'filtered_{seed}.jsonl',
               'rebuilt':ROOT/'results'/'reproduced'/'repair'/f'rebuilt_{seed}.jsonl'}
        train_file=paths[a.data]
        if a.data=='original' and sha(train_file)!=info['data_sha256']:
            raise ValueError('Wrong SFT data')
        allowed={x['task_id'] for x in load(manifest)['entries'] if x['phase']=='cycle2_adapt'}
        replay=[r for r in lines(ROOT/'data'/f'sft_{seed}.jsonl') if r['source_kind']=='cycle1_train_replay']
        actual=lines(train_file)
        if actual[-100:]!=replay or not all(r['source_task_id'] in allowed for r in actual[:-100]):
            raise ValueError('Wrong training provenance')
        train(a.model,train_file,a.output,epochs=info['epochs'],lr=info['lr'],
              seed=info['seed'],accumulation=info['accumulation'],init_adapter=parent)
    else:
        from stream_runner import run
        from qwen38_27b_policy import Qwen38Policy
        if a.stage=='acquire':
            policy=Qwen38Policy(a.model,parent)
            for arm in ['baseline','exploration','jitrl']:
                run(manifest,a.output/arm,('cycle2_adapt',),policy,agent=arm,seed=info['seed'],
                    exploration_mode='none' if arm=='baseline' else 'stagnation')
        else:
            from audit import pair_result,summary
            policy=Qwen38Policy(a.model,a.child or ROOT/'adapters'/seed)
            for label,path,phases in [('new_dev',manifest,('cycle2_dev',)),
                                     ('old_dev',ROOT/'data'/'legacy.json',('dev',)),
                                     ('final',manifest,('cycle2_final','cycle1_revisit','legacy_revisit')),
                                     ('opaque',ROOT/'data'/f'{seed}_opaque.json',('cycle2_final',))]:
                run(path,a.output/label,phases,policy,agent='baseline',seed=info['seed'],learn_phases=())
                if label=='old_dev':
                    continue
                entries={x['task_id']:x for x in load(path)['entries']}
                stats=summary([pair_result(seed,label,entries[r['task_id']],[d['action'] for d in r['decisions']])
                               for r in lines(a.output/label/'episodes.jsonl') if r['phase'].startswith('cycle2_')])
                (a.output/label/'stock_audit.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
                print(label,stats)

if __name__=='__main__':
    main()
