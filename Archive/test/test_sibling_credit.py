from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from sibling_credit import fork,proposals,gate,forward_kl

class SiblingCreditTests(unittest.TestCase):
    def test_proposes_observed_token_after_shared_prefix(self):
        self.assertEqual(fork([4,7,9],[4,8,2],50),(1,7,8))
        self.assertIsNone(fork([4,7],[4,7,9],50))
        self.assertIsNone(fork([4],[4],50))
    def test_ranking(self):
        choices=proposals([1,2,3],[[1,4],[1,4,5],[1,2,5]],eos=100)
        self.assertEqual(choices,[(1,2,4),(2,3,5)])
    def test_gate(self):
        repairs=[{'hard':i<3} for i in range(5)]
        guards=[{'hard':i<3} for i in range(8)]
        self.assertTrue(gate(repairs,guards));self.assertFalse(gate(repairs[:-1],guards))
    def test_forward_kl(self):
        import torch
        x=torch.tensor([.8,.2]).log();y=torch.tensor([.5,.5]).log()
        self.assertAlmostEqual(float(forward_kl(x,x)),0.,places=6)
        self.assertGreater(float(forward_kl(x,y)),0.)
