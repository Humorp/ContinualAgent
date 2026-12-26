"""Check the two interventions independently of model fitting."""
import unittest
from ablation import *
from protocol import replay
from repair import shorten


class AblationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=prepare()

    def test_panel(self):
        self.assertEqual(self.cfg['files']['panel.json'],sha(TRIAL/'inputs'/'panel.json'))
        self.assertEqual(self.cfg['parent'],read(TRIAL/'design.json')['parent'])
        self.assertEqual(len(self.cfg['fits']),6)
        self.assertEqual({x['seed'] for x in self.cfg['fits']},{17,29,43})
        self.assertEqual([x['cues'] for x in self.cfg['fits']],[12,7,12,3,12,5])

    def test_original_only_changes_target(self):
        for b,n in zip(SEEDS,(7,3,5),strict=True):
            original=read(TRIAL/'inputs'/f'{b}_original.json')
            replacement=read(NEW/'inputs'/f'{b}_replace.json')
            changed=[]
            for i,(r,s) in enumerate(zip(original,replacement,strict=True)):
                if r!=s:
                    self.assertEqual(s,dict(r,completion='8'))
                    self.assertEqual(r['completion'],'3')
                    self.assertEqual(state(r)['last_error'],'ORDER_RECONCILIATION_REQUIRED')
                    self.assertTrue(r['source_task_id'].startswith('train-cycle2-'))
                    changed.append(i)
                elif r['source_kind']!=OLD:
                    self.assertNotEqual(state(r)['last_error'],ERROR)
            self.assertEqual(len(changed),n)

    def test_exact_replay_and_order(self):
        for b in SEEDS:
            old=read(TRIAL/'inputs'/f'{b}_original.json')
            for arm in ARMS:
                new=read(NEW/'inputs'/f'{b}_{arm}.json')
                self.assertEqual([(i,r) for i,r in enumerate(old) if r['source_kind']==OLD],
                                 [(i,r) for i,r in enumerate(new) if r['source_kind']==OLD])
                self.assertEqual(sum(r['source_kind']!=OLD for r in new),64)

    def test_unweighted_pool_recreates_batch(self):
        for b in SEEDS:
            pool=lines(ROOT/'results'/'reproduced'/'repair'/f'rebuilt_{b}.jsonl')
            weighted=pool[:-100]
            unique=list({str(r):r for r in weighted}.values())
            self.assertEqual((len(weighted),len(unique)),(168,120))
            for r in unique:
                self.assertEqual(weighted.count(r),3 if r['completion']=='8' else 1)
            seed=read(ROOT/'data'/'training.json')[str(b)]['seed']
            rows=sample(unique,64,seed)+sample(pool[-100:],32,seed+1000)
            random.Random(seed+2000).shuffle(rows)
            self.assertEqual(rows,read(NEW/'inputs'/f'{b}_single.json'))

    def test_targets_replay_in_simulator(self):
        log=lines(ROOT/'data'/'historical.jsonl')
        for b in SEEDS:
            train={e['task_id']:e for e in load(ROOT/'data'/f'{b}.json')['entries'] if e['phase']=='cycle2_adapt'}
            actions={r['task']:r['actions'] for r in log if r['arm']=='jitrl' and r['seed']==b}
            for arm in ARMS:
                for row in read(NEW/'inputs'/f'{b}_{arm}.json'):
                    if not cue(row):
                        continue
                    key=row['source_task_id']
                    e=train[key]
                    start,_=shorten(e,actions[key])
                    env=replay(e,actions[key][:start]+['report_stock','finish'])
                    self.assertTrue(score(env)['exact'])
                    self.assertEqual(env.events[-2]['before'],state(row))


if __name__=='__main__':
    unittest.main()
