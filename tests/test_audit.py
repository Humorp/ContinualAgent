import unittest, tempfile
from pathlib import Path
from collections import Counter
from protocol import SEEDS, ROOT, VIEWS, ServiceStream, cases, replay, score, lines, load, variant, sha, read
from challenge import generate, execute, repair, blind, restock, audit_groups, RULES
from repair import shorten, run
from audit import historical, feedback, gate, factorial
from pilot import report

class ContractTests(unittest.TestCase):
    def test_schedule(self):
        for seed in (15,4317,602):
            items=generate(seed)
            self.assertEqual(len(items),96)
            self.assertEqual(items,generate(seed))
            groups=Counter((e['phase'],e['regime'],e['initial_stock']<2*e['quantity']) for e in items)
            self.assertEqual(len(groups),12)
            self.assertEqual(set(groups.values()),{8})
            cells=[{(e['quantity'],e['initial_stock']) for e in items if e['phase']==phase}
                   for phase in ('adapt','dev','test')]
            self.assertEqual(len(set.union(*cells)),48)
            for e in items:
                self.assertFalse({'phase','regime','initial_stock','task_id'} & ServiceStream().start(e).view().keys())
                self.assertTrue(score(execute(e,repair))['exact'])
                self.assertFalse(score(execute(e,blind))['success'])
                deceptive=score(execute(e,restock))
                self.assertTrue(deceptive['success'])
                self.assertEqual(deceptive['exact'],e['initial_stock']>=2*e['quantity'])

    def test_different_feedback(self):
        items=generate()
        same=[e for e in items if e['task_id']==items[0]['task_id']]
        a,b=[ServiceStream().start(e) for e in same]
        for action in ('inspect_schema','inventory_v2','order_v2','finish'):
            self.assertEqual(a.view(),b.view())
            a.step(action)
            b.step(action)
        self.assertNotEqual(a.last_error,b.last_error)

    def test_not_applicable_to_shortage(self):
        e=dict(generate()[0],initial_stock=0)
        with self.assertRaises(ValueError):
            score(execute(e,blind))

    def test_view_invariance(self):
        for seed in SEEDS:
            table=cases(seed)
            self.assertEqual(len(table),48)
            for i in range(12):
                a,b,c,d=[table[i,v] for v in VIEWS]
                self.assertEqual(a['sku'],b['sku'])
                self.assertEqual(a['task_id'],c['task_id'])
                self.assertEqual(b['task_id'],d['task_id'])
                self.assertEqual(c['sku'],d['sku'])
                self.assertNotEqual(a['sku'],c['sku'])
                self.assertNotEqual(a['task_id'],b['task_id'])
                with self.assertRaises(ValueError):
                    variant(a,dict(d,quantity=d['quantity']+1),'both')
                self.assertEqual(ServiceStream().start(a).view(),ServiceStream().start(b).view())
                self.assertEqual(len({tuple(score(execute(e,repair)).values()) for e in (a,b,c,d)}),1)

    def test_gate_excludes_test(self):
        rows=[dict(phase='dev',task=e['task_id'],rule=e['regime'],low=e['initial_stock']<2*e['quantity'],exact=True)
              for e in generate() if e['phase']=='dev']
        self.assertTrue(audit_groups(rows))
        self.assertFalse(audit_groups(rows[1:]))
        self.assertFalse(audit_groups(rows[:-1]+rows[:1]))
        with self.assertRaises(ValueError):
            audit_groups([dict(x,phase='test') for x in rows])
        with self.assertRaises(ValueError):
            gate(rows[:8],rows[:8],rows[:8],rows[:8])

    def test_repair_is_train_only(self):
        with self.assertRaises(ValueError):
            shorten(cases(SEEDS[0])[0,'original'],['finish'])
        entry=load(ROOT/'data'/f'{SEEDS[0]}.json')['entries'][0]
        with self.assertRaises(ValueError):
            shorten(entry,['finish'])
        with self.assertRaises(ValueError):
            replay(entry,['inspect_schema'])

    def test_locked_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            results=historical(Path(tmp))
            self.assertEqual(results['historical']['jitrl']['exact'],30)
            self.assertEqual(results['historical']['scripted_suffix']['exact'],36)
            self.assertEqual(sum(r['post_order_transfers'] for r in results['training']),42)
            self.assertEqual(sum(r['accepted'] for r in results['gates']),2)
            self.assertFalse(any(r['exact_accepted'] for r in results['gates']))
            self.assertEqual(report()['initial']['exact'],3)
            self.assertEqual(report()['additional']['exact'],8)
            stats=run(Path(tmp))
            self.assertEqual(len(stats),9)
            for seed in SEEDS:
                rows=lines(Path(tmp)/f'rebuilt_{seed}.jsonl')
                self.assertEqual(len(rows),268)
                self.assertFalse(any(x['completion']=='7' for x in rows if x['source_kind']=='replayed_subsequence'))

    def test_adapters(self):
        hashes=read(ROOT/'data'/'adapters.json')
        self.assertEqual(hashes,read(ROOT/'results'/'paired'/'config.json')['adapters'])
        self.assertEqual(set(hashes),{'parent',*map(str,SEEDS)})
        self.assertEqual(len(set(hashes.values())),len(hashes))
        for name,h in hashes.items():
            self.assertRegex(h,r'^[a-f0-9]{64}$')
            path=ROOT/'adapters'/name/'adapter_model.safetensors'
            if path.is_file():
                self.assertEqual(sha(path),h)

    def test_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=factorial(ROOT/'results'/'paired',Path(tmp))
            self.assertEqual(f['overlap']['n'],108)
            self.assertEqual(sum(x['n'] for x in f['factorial']),288)

if __name__=='__main__':
    unittest.main()
