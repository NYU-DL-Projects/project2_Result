from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project2_starterkit"))
from test_branch_odds import Tokenizer
from later_digit_sampler import ResultDigits
from paired_late_screen import observed


class HotDigitTests(unittest.TestCase):
    def test_broadening_preserves_mass_on_digits_and_all_nondigits(self):
        policy=ResultDigits(Tokenizer(),2.5)
        raw=torch.tensor([[7.,3.,1.,-2.,0.,1.,2.,-4.,1.,1.,0.,0.,3.,1.,0.,0.]]).repeat(8,1)
        ids=torch.tensor([[4,2,10,11,7,0,12,11]]*8)
        before_change=policy.processor([True]*8,0,ids,raw)
        original=super(ResultDigits,policy).processor([True]*8,0,ids,raw)
        torch.testing.assert_close(before_change,original)
        two=torch.cat((ids,torch.tensor([[3,12,11]]*8)),dim=1)
        torch.testing.assert_close(policy.processor([True]*8,0,two,raw),raw)
        ids=torch.cat((two,torch.tensor([[4,12,11]]*8)),dim=1)
        alt=policy.processor([True]*8,0,ids,raw)
        before,after=raw.softmax(-1),alt.softmax(-1)
        torch.testing.assert_close(before[:,:10].sum(-1),after[:,:10].sum(-1))
        torch.testing.assert_close(before[:,10:],after[:,10:])
        self.assertTrue(torch.equal(raw[:2],alt[:2]))
        self.assertLess(after[2,0],before[2,0])
        self.assertGreater(after[2,7],before[2,7])
        self.assertTrue(torch.equal(alt[2],alt[6]))

    def test_sampling_and_replay_after_shuffle_and_first_step_weight(self):
        p=ResultDigits(Tokenizer(),2.5)
        ids=torch.tensor([[4,2,10,11,7,0,12,11,8,3,13,11,4,5,12,11,1,8,15,2,12,11,6,0,13,11,5]]*8)
        active=[True]*7+[False]
        raw=torch.randn(8,ids.size(1),16,generator=torch.Generator().manual_seed(7),requires_grad=True)
        replayed=raw.detach().clone().requires_grad_()
        vals=[]
        for col in range(ids.shape[1]):
            z=p.processor(active,0,ids[:,:col],raw[:,col])
            vals.append(z.log_softmax(1).gather(1,ids[:,col:col+1]))
        sampled=torch.cat(vals,1)
        order=torch.tensor([7,4,2,5,1,0,3,6])
        for subset in order.chunk(2):
            p.replay_native=subset%8>=4;p.replay_hot=subset%4>=2
            local,ys=replayed[subset],ids[subset]
            orig=local.log_softmax(-1).gather(-1,ys[:,:,None]).squeeze(-1)
            result=p.logps(local,ys,orig,[active[i] for i in subset.tolist()])
            torch.testing.assert_close(result,sampled[subset])
            result.sum().backward()
        sampled.sum().backward()
        want=raw.grad.clone();want[:7,5]*=16
        torch.testing.assert_close(want,replayed.grad)

class WrittenAlternativesTests(unittest.TestCase):
    def test_later_contrast_uses_only_the_final_label(self):
        question = "42 * 73 - 16"
        prefix = "42 * 70 = 11\n42 * 3 = 22\n11 + 22 = "
        hit = prefix + "102\n102 - 16 = 3050\nFINAL: 3050"
        miss = prefix + "202\n202 - 16 = 1099\nFINAL: 1099"
        result = observed(question, [hit, miss] * 4, 3050)
        self.assertEqual(result, dict(contrast=True, linked=8, correct=4,
                                      correct_linked=4, covered=True))
        self.assertFalse(observed(question, [hit] * 8, 3050)["contrast"])

    def test_nonlinked_answers_do_not_supply_a_late_contrast(self):
        outputs = ["42 * 73 = 3066\n3066 - 16 = 3050\nFINAL: 3050",
                   "42 * 73 = 3096\n3096 - 16 = 3080\nFINAL: 3080"] * 4
        result = observed("42 * 73 - 16", outputs, 3050)
        self.assertEqual(result, dict(contrast=False, linked=0, correct=4,
                                      correct_linked=0, covered=False))


if __name__=='__main__':unittest.main()
