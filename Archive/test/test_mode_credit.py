from pathlib import Path
from random import Random
import sys
import unittest

import torch
archive = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(archive/'tools'))
from mode_credit import redistribute

class ModeCreditTests(unittest.TestCase):
    def apply(self,vals,arm,target=True):
        r=torch.tensor([int(v==7) for v in vals],dtype=torch.float32)
        base=(r-r.mean())/(r.std()+1e-4)
        return base,redistribute(vals,7,None,base,arm,target,Random(77))
    def test_budget_and_tied_modes(self):
        vals=[7,7,9,9,8,8,10,None]
        for arm in ('ordinary','shuffle','rival'):
            base,(out,modes,slots)=self.apply(vals,arm)
            self.assertEqual(modes,[2,3,4,5]);self.assertAlmostEqual(base.sum().item(),out.sum().item(),places=5)
            self.assertAlmostEqual(base.abs().sum().item(),out.abs().sum().item(),places=5)
            self.assertTrue(torch.equal(base[[0,1,7]],out[[0,1,7]]))
            if arm=='ordinary':
                self.assertEqual(slots,[]);self.assertTrue(torch.equal(out,base))
            else:
                self.assertEqual(len(set(slots)),4)
                self.assertTrue(torch.all(out[slots]<base[slots]))
                if arm=='rival':self.assertEqual(slots,modes)
    def test_flat_histogram_all_wrong_and_non_target(self):
        for vals,target in (([7,7,7,7,9,8,9,8],True),([9]*6+[8,10],True),([7]*7+[9],True),([7,9,9,9,8,8,8,10],False)):
            base,(out,modes,slots)=self.apply(vals,'rival',target)
            self.assertTrue(torch.equal(out,base));self.assertFalse(slots);self.assertFalse(modes)
    def test_dominant_wrong_examples_and_deterministic_placebo(self):
        vals=[7,9,9,9,8,8,10,7]
        base,(out,modes,slots)=self.apply(vals,'rival')
        self.assertEqual(modes,[1,2,3]);self.assertEqual(modes,slots)
        self.assertTrue(torch.allclose(out[slots],base[slots]*1.5))
        self.assertTrue(torch.allclose(out[[4,5,6]],base[[4,5,6]]*.5))
        self.assertEqual(self.apply(vals,'shuffle')[1][2],self.apply(vals,'shuffle')[1][2])

if __name__=='__main__':unittest.main()
