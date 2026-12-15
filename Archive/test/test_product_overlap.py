from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from product_overlap import covered,features,gate,weights
from product_overlap_sampling import sorted_groups

class OverlapTests(unittest.TestCase):
    def test_only_original_input_strings(self):
        k=covered(['23 * 45 - 12','23 * 5','99 - 17'])
        self.assertEqual(k,{('23','4'),('23','5')})
        self.assertTrue(features('23 * 5',k));self.assertFalse(features('45 * 5',k))
        self.assertFalse(features('23 * 45 - 12',k))
    def test_nonzero_weights(self):
        z=[dict(expression='one',overlap=True),dict(expression='two',overlap=False)]
        self.assertEqual(weights(z,'equal'),{'one':.5,'two':.5})
        self.assertEqual(weights(z,'shared'),{'one':.75,'two':.25})
    def test_independent_thresholds(self):
        z=[dict(overlap=i%2==0,margin=2. if i<6 else 4.) for i in range(24)]
        self.assertTrue(gate(z));z[2]['margin']=4.;self.assertFalse(gate(z))
    def test_matched_across_strata(self):
        rows=[dict(expression=str(i),overlap=i%2==0,candidate=[i,0,[16,17]]) for i in range(52)]
        self.assertEqual(sorted_groups(rows),set(map(str,range(48))))
