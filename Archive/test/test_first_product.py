"""Regression for the first-line-only suffix and independent row release."""
import string
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
try:
    import torch
    from first_product import FirstProduct
except ImportError:
    torch = None


class Alphabet:
    def encode(self,text,**kwargs):
        return [ord(c) for c in text]
    def decode(self,ids,**kwargs):
        return "".join(map(chr,ids))


@unittest.skipIf(torch is None,"PyTorch required for logits masks")
class PrefixTest(unittest.TestCase):
    def test_only_suffix_differs_and_rows_release_independently(self):
        base = torch.arange(128).float().repeat(2,1)
        a,b = "13 * 60 = text","1 * 20 = FINAL"
        for zero in (True,False):
            mask = FirstProduct(Alphabet(),zero).processor(1)
            ids = torch.zeros((2,1),dtype=torch.long)
            for k, step in enumerate(zip(a,b)):
                scores = mask(ids,base)
                if k==6:
                    allowed = torch.isfinite(scores[0]).nonzero().flatten().tolist()
                    self.assertEqual(allowed,list(map(ord,"0" if zero else string.digits)))
                for row, token in enumerate(step):
                    self.assertEqual(scores[row,ord(token)],base[row,ord(token)])
                if k>=len("1 * 20 = "):self.assertTrue(torch.equal(scores[1],base[1]))
                if k>=len("13 * 60 = "):self.assertTrue(torch.equal(scores[0],base[0]))
                ids = torch.cat([ids,torch.tensor([[ord(c)] for c in step])],1)
