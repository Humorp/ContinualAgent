"""Verify paired batches, hidden split boundaries and executable supervision."""
import unittest
from collections import Counter
from successor import *
from protocol import replay


class SuccessorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=design()
        cls.pairs=[(m,read(NEW/'inputs'/f"{m['block']}_replace.json"),
                    read(FOLLOW/'inputs'/f"{m['name']}.json")) for m in cls.cfg['fits']]

    def test_setup(self):
        earlier=read(NEW/'design.json')
        for k in ['parent','lr','updates','accumulation','optimizer','new_per_fit','replay_per_fit',
                  'gate','audit','training_code','parent_config','panel_seed']:
            self.assertEqual(earlier[k],self.cfg[k])
        self.assertEqual(sha(FOLLOW/'inputs'/'panel.json'),earlier['files']['panel.json'])
        self.assertEqual([(m['seed'],m['changed']) for m,_,_ in self.pairs],[(17,11),(29,4),(43,7)])

    def test_only_current_finish_states_change(self):
        for m,baseline,current in self.pairs:
            self.assertEqual(len(current),96)
            self.assertEqual(sum(r['source_kind']==OLD for r in current),32)
            positions=[]
            for i,(a,b) in enumerate(zip(baseline,current,strict=True)):
                if a['source_kind']==OLD or a['completion']!='9':
                    self.assertEqual(a,b)
                else:
                    positions.append(i)
                    self.assertNotEqual(a,b)
                    self.assertEqual(dict(a,prompt=b['prompt']),b)
                    self.assertIsNone(state(b)['last_error'])
                    self.assertEqual(state(b)['remaining_steps'],7)
                    self.assertIn(state(a)['remaining_steps'],[3,4])
            self.assertEqual(positions,m['finish_positions'])
            self.assertEqual(len(positions),m['changed'])

    def test_independent_short_path(self):
        # Derive the expected state without consulting a saved training trajectory.
        for m,_,rows in self.pairs:
            entries={e['task_id']:e for e in load(ROOT/'data'/f"{m['block']}.json")['entries']
                     if e['phase']=='cycle2_adapt'}
            for i in m['finish_positions']:
                row=rows[i]
                e=entries[row['source_task_id']]
                env=replay(e,['inspect_schema','inventory_v2','order_v2','finish','report_stock','finish'])
                self.assertEqual(env.events[4]['before']['last_error'],ERROR)
                self.assertEqual(state(row),env.events[5]['before'])
                self.assertTrue(score(env)['exact'])

    def test_historical_inputs_frozen(self):
        for m,_,_ in self.pairs:
            path=NEW/'inputs'/f"{m['block']}_replace.json"
            self.assertEqual(sha(path),m['previous_input'])
            self.assertEqual(m['previous_input'],read(NEW/'metrics.json')[path.stem]['input_sha256'])


if __name__=='__main__':
    unittest.main()
