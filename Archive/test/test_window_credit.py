from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from window_credit import sites,passed
from window_training import transformed

class WindowCreditTests(unittest.TestCase):
    def test_last_equation_only(self):
        s='20 * 10 = 200\n200 - 75 = 125\nFINAL: 125'
        ids=[int(c) if c.isdigit() else 12 for c in s]
        self.assertEqual(sites(s,ids,list(range(10))),[s.index('125'),s.index('125')+1])
        self.assertEqual(sites('FINAL: 125',[12]*10,list(range(10))),[])
    def test_syntax_allows_wrong_result(self):
        s='20 * 10 = 839\nFINAL: 839'
        ids=[int(c) if c.isdigit() else 12 for c in s]
        self.assertEqual(sites(s,ids,list(range(10))),[s.index('839'),s.index('839')+1])
    def test_gate(self):
        rows=[dict(no_previous_hit=i<2,group={'paths':[[1,2],[3,4 if i<2 else 2]]}) for i in range(4)]
        self.assertTrue(passed(rows)); self.assertFalse(passed(rows[1:]))
        rows[0]['no_previous_hit']=False;self.assertFalse(passed(rows))
    def test_processor(self):
        import torch
        x=torch.tensor([[2.,-1.,3.,0.]],requires_grad=True);hist=torch.tensor([[0,1,1]]);ids=torch.tensor([1])
        expected=torch.log_softmax(torch.tensor([2./1.1,-1.1,3.,0.]),0)[1]
        out=transformed(x,ids,hist)
        self.assertAlmostEqual(out.item(),expected.item(),places=5)
        out.sum().backward();self.assertIsNotNone(x.grad)
