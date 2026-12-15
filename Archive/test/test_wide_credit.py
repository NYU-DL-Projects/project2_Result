from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from wide_credit import policy_mass,question_weights,select,passes

class WideCreditTests(unittest.TestCase):
    def test_symmetric_ambiguity(self):
        self.assertEqual(policy_mass(0),1)
        self.assertEqual(policy_mass(2),policy_mass(-2))
        self.assertLess(policy_mass(6),.02)
    def test_normalized_weight(self):
        rows=[dict(expression='a',margin=0.),dict(expression='b',margin=30.)]
        w=question_weights(rows,'native');self.assertAlmostEqual(sum(w.values()),1)
        self.assertAlmostEqual(w['a']/w['b'],20.)
    def test_selection_prefers_error(self):
        r=[dict(expression=str(i),candidates={'product':[i,1,[2,3]]},miss=i==29) for i in range(30)]
        chosen=select(r)
        self.assertIn('29',chosen);self.assertNotIn('27',chosen)
    def test_signal_gate(self):
        rows=[dict(family='product' if i%2 else 'subtraction',miss=i<2,margin=4. if i<10 else .5) for i in range(20)]
        self.assertTrue(passes(rows));self.assertFalse(passes(rows[1:]))
