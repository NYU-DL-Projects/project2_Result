from collections import Counter
from pathlib import Path
import sys
import unittest
archive=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(archive/'tools'),str(archive/'project2_starterkit')]
import ranked_errors as e

class RankedErrorTests(unittest.TestCase):
    q='23 * 45 - 12'

    def test_mixed_percentile_preserves_exact_invalid_and_ties(self):
        self.assertEqual(e.wrong_final_offsets(self.q,[100,101,130,70,e.INVALID],100),[0,.25,-.125,-.125,0])
        self.assertEqual(e.wrong_final_offsets(self.q,[100,101,99,e.INVALID],100),[0]*4)
        self.assertEqual(e.wrong_final_offsets(self.q,[100,99,e.INVALID],100),[0]*3)
        self.assertEqual(e.wrong_final_offsets(self.q,[99,101,120,e.INVALID],100),[0]*4)
        self.assertEqual(e.wrong_final_offsets('23 + 45',[100,101,140],100),[0]*3)

    def test_shared_outcome_and_all_wrong_policies(self):
        self.assertEqual(e.shared_rewards(self.q,[100,e.INVALID,102],100),[1,0,0])
        self.assertEqual(e.shared_rewards(self.q,[102,e.INVALID,350],100),[-.02,-1,-1])
        self.assertEqual(e.shared_rewards('23 + 45',[102,e.INVALID,350],100),[0]*3)

    def test_selected_rows_and_gates(self):
        kit=archive/'project2_starterkit'
        items=e.questions(e.read_rows(kit/'train.csv'))
        self.assertEqual(len({r['id'] for r in items}),500)
        self.assertFalse({r['id'] for r in items} & {r['id'] for r in e.split_rows(kit,'holdout')})
        self.assertEqual(Counter(e.template_of(r['expression']) for r in items),
                         {t:250 if t==e.pilot.HARD else 50 for t in e.TEMPLATES})
        m=lambda total,h:{'all':{'correct':total},'templates':{e.pilot.HARD:{'correct':h}}}
        scores={'parent':m(281,31),'control':m(282,30),'rank':m(281,32)}
        self.assertEqual(e.select_endpoint(scores),'parent')
        scores.update(control=m(282,32),rank=m(282,32))
        self.assertEqual(e.select_endpoint(scores),'control')
        scores['rank']=m(282,33)
        self.assertEqual(e.select_endpoint(scores),'rank')
