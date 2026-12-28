import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rehop import assets, prepare, report, runner, score, efficiency
from rehop.engine.front.strict_entity_anchor import StrictEntityAnchor
from rehop.engine.post.terminal_guard_v1 import needs_plain_retry, commit


class FrozenData(unittest.TestCase):
    def test_engine(self):
        self.assertEqual(prepare.verify_engine(prepare.ROOT/'engine', partial=True), 44)
        m = prepare.manifest('sources.sha256')
        self.assertEqual(len(m), 51)
        self.assertEqual(sum(x.startswith('front/EAIR/') for x in m), 6)

    def test_assembly_rejects_unknown_code(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'hop.py').write_text("raise Exception('should not run')")
            with self.assertRaises(ValueError):
                prepare.assemble(root, root)
            self.assertFalse((root/'engine').exists())

    def test_training(self):
        self.assertEqual(assets.verify_training(), {'ANSWER':250, 'BIND':450, 'DEFER':300})
        for seed in assets.SEEDS:
            self.assertIn(f'adapters/{seed}/adapter_model.safetensors', prepare.manifest('assets.sha256'))

    def test_visibility(self):
        def row(i, relation):
            return dict(case_id=i, questions=['a','b','c'], new_answer='gold',
                requested_rewrite=[dict(subject='Ada',prompt='{} '+relation,
                    target_new=dict(id='B',str='Bee'),relation_id=relation)],
                orig=dict(edit_triples=[['A',relation,'B']],
                          new_triples=[['A','p','B']],new_triples_labeled=[['Ada','p','Bee']]))
        obj = prepare.make_inputs([row(1,'p'),row(2,'q')])
        self.assertEqual([x['hidden'] for x in obj['cases']], [[],[0]])
        self.assertEqual(set(obj['cases'][0]), {'case_id','questions','hidden'})
        self.assertNotIn('gold', json.dumps(obj))

    def test_file_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'a'
            f.write_bytes(b'abc')
            self.assertEqual(prepare.digest(f,git=True), hashlib.sha1(b'blob 3\x00abc').hexdigest())
            self.assertEqual(prepare.digest(f), hashlib.sha256(b'abc').hexdigest())


class Scoring(unittest.TestCase):
    def test_counts(self):
        x = score.match(['a','a','a','b','','','x','x','x'], [{'a'},{'b'},{'y'}])
        self.assertEqual(score.tally(x, np.array([0,0,1]))['correct'],dict(SCA=1,LCA=2,QAcc=4))
        self.assertEqual(score.norm('   NiCE   City...  '),'nice city')

    def test_failures_and_keys(self):
        data = [dict(c=1,i=i,final='A') for i in range(3)]
        data[0]['failure'] = 'budget'
        data[2]['stop'] = 'failure'
        cases = [dict(case_id=1,questions=['a','b','c'])]
        self.assertEqual(score.predictions(cases,data),['','a',''])
        for bad in (data[::-1],data[:-1],data[:2]+[data[0]], [dict(data[0], c=True)]+data[1:]):
            with self.assertRaises(ValueError):
                score.predictions(cases,bad)

    def test_transitive_clustering(self):
        rows = [dict(orig=dict(edit_triples=[(name,'p','x') for name in names]))
                for names in ('A','B','AB','C')]
        ids = score.groups(rows)
        self.assertEqual(len(set(ids[:3])),1)
        self.assertNotEqual(ids[0],ids[3])

    def test_paired(self):
        x = np.asarray([[1,1,1],[0,0,1]],dtype=np.int8)
        y = np.asarray([[0,0,0],[1,1,1]],dtype=np.int8)
        result = score.compare([x],y,np.array([0,0]))
        self.assertEqual(result['SCA'],dict(delta_pp=0,CI95_shared_edits_pp=[0,0],rescued=1,harmed=1))
        self.assertEqual(result['LCA']['delta_pp'],50)
        self.assertEqual(result['QAcc']['harmed'],2)

    def test_archived_counts(self):
        out = report.summary()
        self.assertEqual(sum(row['n_runs'] for row in out),52)
        self.assertEqual(len(out),24)


class Boundaries(unittest.TestCase):
    def test_ablations(self):
        for mode, flags in {
                'full':(1,1,1,1),'no_anchor':(0,1,1,1),'no_selector':(1,0,1,1),
                'no_graph':(1,1,0,1),'no_suffix':(1,1,1,0),'no_repair':(1,1,0,0),
                'no_both':(1,0,0,0)}.items():
            p = runner.plan(mode, 'qwen', 'cf', 17)
            self.assertEqual(tuple(p[k] for k in ('anchor','selector','graph','local_repair')),flags)
            self.assertEqual(p['suffix_trial'],p['terminal_search'])
            self.assertEqual(p['subject_review'],p['anchor'])
            self.assertTrue(p['terminal_guard'])
            self.assertEqual(p['adapter_seed'],17 if flags[1] else None)
            for _,file,*_ in runner.stages(mode):
                folder = prepare.ROOT if file.startswith('ablations/') else prepare.ROOT/'engine'
                self.assertTrue((folder/file).is_file())

    def test_anchor(self):
        anchor = StrictEntityAnchor({'t':[('A','p','B')], 'u':[('A','r','C')]}, {'ada':'A'})
        self.assertEqual(anchor.resolve('Ada','Where was Ada born?'),'A')
        self.assertIsNone(anchor.resolve('Ada','Where was Adam born?'))
        self.assertEqual(anchor.candidates('A',{('A','p'):{'B'}},[]),[0])
        self.assertEqual(anchor.candidates('A',{('A','p'):{'B'}},[0]),[])

    def test_endpoint(self):
        tr = [dict(phase1=dict(action='DEFER'), fallback=False, retrieved=['t'], answer='x')]
        route = dict(protected=False, pick=None, stop='retain', answer='x')
        self.assertTrue(needs_plain_retry(route, tr,['y']))
        self.assertFalse(needs_plain_retry(route, tr,['X.']))
        self.assertFalse(needs_plain_retry(dict(route,protected=True),tr,['y']))
        self.assertFalse(needs_plain_retry(dict(route,pick={'kind':'pair'}),tr,['y']))
        self.assertEqual(commit('x',dict(stop='abstain',answer='y')),'x')

    def test_control(self):
        self.assertEqual(runner.stages('eair'), [('eair','eair/plain.py')])
        self.assertEqual(runner.stages('no_graph')[-1][0],'post')
        self.assertEqual(runner.stages('no_suffix')[-1][0],'endpoint')
        self.assertEqual(runner.stages('no_both')[-1][0],'endpoint')
        self.assertEqual(runner.stages('no_repair')[-1][1],'ablations/no_dtpj.py')
        with self.assertRaises(ValueError):
            runner.plan('eair','qwen14','trm',42)


if __name__=='__main__':
    unittest.main()
