import json,unittest,itertools
from pathlib import Path
from protocol_checks import check_roles,choose_global,select_parents

class TestFreeze(unittest.TestCase):
    def test_roles(self):
        a=dict(sample_id='p0',group_id='parent_1',role='train',rgb_sha256='0'*64)
        b=dict(sample_id='p1',group_id='parent_2',role='test',rgb_sha256='2'*64)
        self.assertEqual(check_roles([a,b]),{'train':1,'test':1})
        for c in [dict(b,group_id='parent_1'),dict(b,rgb_sha256='0'*64),dict(b,sample_id='p0')]:
            with self.assertRaises(ValueError): check_roles([a,c])
    def test_parents(self):
        self.assertEqual(select_parents(['a','b','c','c'],2),select_parents(['c','b','a'],2))
        with self.assertRaises(ValueError):select_parents(['a','a'],2)
    def test_choice(self):
        p=json.loads(Path(__file__).with_name('protocol.json').read_text(encoding='utf-8'))
        spec=p['global_selection']
        rows=[dict(role='development_validation',cap=k,rho=r,seed=s,
                   recall_at_fpr_1pct=.7009 if k==128 else .70)
            for k,r,s in itertools.product(spec['cap_candidates'],spec['fusion_candidates'],spec['seeds'])]
        self.assertEqual(len(rows),45)
        h=choose_global(rows,p)
        self.assertEqual((h['cap'],h['rho']),(64,0))
        with self.assertRaises(ValueError):choose_global(rows[1:],p)
        rows[-1]['role']='test'
        with self.assertRaises(ValueError):choose_global(rows,p)

if __name__=='__main__':unittest.main()
