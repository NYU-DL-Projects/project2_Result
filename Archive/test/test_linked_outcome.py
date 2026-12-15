from pathlib import Path
import sys
import unittest

import torch

a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a/"tools"), str(a/"project2_starterkit")]
import linked_outcome as s


class SuffixTests(unittest.TestCase):
    def test_only_mixed_finals_within_the_same_written_method(self):
        question = "24 * 73 - 18"
        def chain(last):
            # Deliberately arbitrary intermediate strings. Only the supplied final label decides the sign.
            return f"24 * 70 = 5\n24 * 3 = 6\n5 + 6 = 7\n7 - 18 = {last}\nFINAL: {last}"
        texts = [chain(100), chain(100), chain(99)] + ["FINAL: 100"] * 5
        result = s.linked_outcomes(question, texts, 100)
        self.assertAlmostEqual(0, sum(result))
        self.assertAlmostEqual(result[0], 2/3)
        self.assertAlmostEqual(result[2], -4/3)
        self.assertEqual(result[3:], [0.]*5)
        self.assertEqual(s.linked_outcomes(question, [chain(99)]*8, 100), [0.]*8)
        self.assertEqual(s.linked_outcomes(question, [chain(100)]*8, 100), [0.]*8)
        self.assertEqual(s.linked_outcomes("24 + 73", texts, 100), [0.]*8)
        self.assertEqual(s.linked_outcomes("24 * 70 - 18", texts, 100), [0.]*8)

    def test_gradient_on_suffix_digits_only_and_shuffle_safe(self):
        # Digits in the two opening operands, the first '=', punctuation and padding receive zero extra gradient.
        ids = torch.tensor([[2, 8, 3, 12, 4, 9, 5, 12, 6, 15, 2]] * 3)
        mask = torch.ones_like(ids); mask[:, -1] = 0
        which = s.digit_suffix(ids, mask, torch.arange(8), torch.tensor([12]))
        self.assertEqual(which[0].nonzero().flatten().tolist(), [4, 6, 8])
        adv = torch.tensor([0.5, -0.5, 0.0])
        z = torch.randn(ids.shape, requires_grad=True)
        order = torch.tensor([1,2,0])
        loss = s.extra_loss(z[order], adv[order], which[order], mask[order])
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(z.grad, -adv[:,None]*which/mask.sum())
        self.assertEqual(z.grad[0,:4].abs().sum().item(), 0)
        self.assertLess(z.grad[0,4].item(), 0)
        self.assertGreater(z.grad[1,4].item(), 0)

if __name__ == '__main__':
    unittest.main()
