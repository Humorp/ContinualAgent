"""Invariants for the matched protocol and summary metrics (no GPU required)."""
import unittest,copy
from analyze import replay_rollout,measure
from design import *
from repair import state

class MatchedTest(unittest.TestCase):
    def test_inputs(self):
        cfg=plan()
        for seed in SEEDS:
            prev=None
            for arm in ARMS:
                rows=read(TRIAL/'inputs'/f'{seed}_{arm}.json')
                self.assertEqual(len(rows),96)
                replay=[(i,r) for i,r in enumerate(rows) if r['source_kind']=='cycle1_train_replay']
                self.assertEqual(len(replay),32)
                if prev is not None:
                    self.assertEqual(prev,replay)
                prev=replay
                self.assertTrue(all(state(r)['quantity']<=4 for r in rows))
                self.assertFalse(any('test_' in x['source_task_id'] for x in rows))
                if arm=='rebuilt':
                    self.assertTrue(all(x['completion']=='8' for x in rows
                                        if state(x)['last_error']=='ORDER_RECONCILIATION_REQUIRED'))
        self.assertEqual(len(cfg['fits']),9)

    def test_coverage(self):
        panel=make_panel()
        for phase,count in [('dev_new',8),('test_new',12),('test_range',8)]:
            rows=[e for e in panel if e['phase']==phase]
            self.assertEqual(len(rows),count)
            self.assertEqual(sum(e['initial_stock']<2*e['quantity'] for e in rows),count//2)
            self.assertTrue(all((r['quantity']>4)==(phase!='test_range') for r in rows))
        for phase in ('dev_old','test_old'):
            self.assertEqual({(e['regime'],e['scenario']) for e in panel if e['phase']==phase},set(RULES))

    def test_no_test_peeking(self):
        rows=[dict(task=e['task_id'],phase=e['phase'],success=True,exact=True,calls=5,
                   first_response=None,transfers=0,low=False) for e in make_panel()]
        self.assertTrue(measure(rows,rows)['gate'])
        failed=copy.deepcopy(rows)
        next(r for r in failed if r['phase']=='test_old')['success']=False
        self.assertTrue(measure(failed,rows)['false_accept'])
        next(r for r in failed if r['phase']=='dev_new')['exact']=False
        self.assertFalse(measure(failed,rows)['gate'])
        parent=copy.deepcopy(rows)
        for r in parent:
            if r['phase']=='dev_old':
                r['success']=False
        self.assertFalse(measure(rows,parent)['gate'])

    def test_replay_contract(self):
        e=next(x for x in make_panel() if x['phase']=='test_new')
        env=execute(e,repair)
        a=[x['action'] for x in env.events]
        z=[[float(c==t) for c in ACTIONS] for t in a]
        record=dict(i=0,name='mock',task=e['task_id'],phase=e['phase'],scores=z,actions=a,calls=len(a),
                    success=True,exact=True)
        self.assertTrue(replay_rollout(record,e,'mock',0)['exact'])
        record['exact']=False
        with self.assertRaises(AssertionError):
            replay_rollout(record,e,'mock',0)
        record['exact']=True
        record['scores'][0]=[0.0]*8+[1.]
        with self.assertRaises(AssertionError):
            replay_rollout(record,e,'mock',0)

if __name__=='__main__':
    unittest.main()
