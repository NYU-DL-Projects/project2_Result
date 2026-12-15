import sys
import unittest
from pathlib import Path

a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a/'tools'),str(a/'project2_starterkit')]
from split_bonus import group_credit, compare_groups, product_pair
from split_trial import select

class SplitCreditTests(unittest.TestCase):
    q = '73 * 78 - 70'
    direct = 'FINAL: 5624'
    split = '70 * 78 = 11\n3 * 78 = 12\n12 + 11 = 14\n14 - 70 = 5624\nFINAL: 5624'

    def test_centered_bonus_changes_even_a_single_success(self):
        draws=[self.split]+['FINAL: 5']*7
        a,b=[group_credit(self.q,draws,5624,bonus) for bonus in (.1,.3)]
        self.assertEqual(sum(a['eligible']),1)
        self.assertAlmostEqual(sum(b['offsets']),0)
        self.assertAlmostEqual(b['offsets'][0]-a['offsets'][0],.175)
        self.assertEqual(group_credit(self.q,[self.split]*8,5,.3)['offsets'],[0]*8)
        self.assertEqual(group_credit(self.q,[self.split]*8,5624,.3)['offsets'],[0]*8)
        self.assertAlmostEqual(group_credit(self.q,[self.split]+[self.direct]*7,5624,.3)['offsets'][0],.25*.3*7/8)
        rows=[dict(expression=self.q, draw=i, completion=t) for i,t in enumerate(draws)]
        self.assertEqual(compare_groups(rows,{self.q:5624})['differing_groups'],1)

    def test_incomplete_pair_is_diagnostic_only(self):
        text='3 * 78 = 45\n78 * 70 = 90\nFINAL: 5624'
        self.assertEqual(product_pair(self.q,text),(True,True))
        self.assertFalse(any(group_credit(self.q,[text]*8,5624,.3)['eligible']))
        self.assertEqual(product_pair(self.q,text.replace('3 *','13 *')),(True,False))
        self.assertEqual(product_pair(self.q,'73 * 78 = 12\nFINAL: 5624'),(False,False))

    def test_fifty_expressions_in_one_arm(self):
        def metric(k,x):
            return {'distinct_joint':list(range(k)), 'draws':{'exact':x,'draws':1984}}
        scores={'second':metric(35,1000),'first':metric(50,900),'either':metric(42,1020)}
        self.assertIsNone(select(scores))
        scores['first']=metric(50,901)
        self.assertEqual(select(scores),'first')

    def test_nested_group_coverage_uses_draw_and_question_denominators(self):
        from split_exploration import coverage
        draws=[dict(expression=self.q,draw=i,completion=(self.split if i==8 else self.direct),finished=True) for i in range(32)]
        eight,sixteen,thirtytwo=[coverage(draws,{self.q:5624},n) for n in (8,16,32)]
        self.assertEqual([r['questions_joint'] for r in (eight,sixteen,thirtytwo)],[0,1,1])
        self.assertEqual(sixteen['joint_per_1000_draws'],62.5)
        self.assertEqual(thirtytwo['joint_per_1000_draws'],31.25)
        self.assertEqual(thirtytwo['differing_groups'],1)
        with self.assertRaises(ValueError):
            coverage(draws[1:],{self.q:5624},16)
