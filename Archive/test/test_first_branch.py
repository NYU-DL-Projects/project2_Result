import sys
import unittest
from pathlib import Path

import torch

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from first_branch_reward import branch_reward, split_start
from soft_zero_policy import FirstProductBias
from stop_after_work import stop_reward


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        if text.isdigit():
            return [int(text)]
        return {" * ": [12, 11], " = ": [13, 11]}[text]

    def decode(self, ids):
        return {(12, 11): " * ", (13, 11): " = "}[tuple(ids)]


class BranchCreditTest(unittest.TestCase):
    def test_structure_is_independent_of_intermediate_values(self):
        q = "42 * 73 - 50"
        prefix = "42 * 70 = 12345\n"
        self.assertEqual(branch_reward(q, prefix + "FINAL: 8", 3016), .22)
        two = prefix + "3 * 42 = 98765\n"
        self.assertEqual(branch_reward(q, two + "FINAL: 8", 3016), .28)
        self.assertEqual(branch_reward(q, two + "FINAL: 3016", 3016), 1.20)
        linked = two + "12345 + 98765 = 88\n88 - 50 = 3016\nFINAL: 3016"
        self.assertEqual(branch_reward(q, linked, 3016), 1.4)

    def test_excludes_original_product_wrong_digit_and_double_count(self):
        q = "42 * 73 - 50"
        for first in ["42 * 73 = 17", "42 * 80 = 17", "41 * 70 = 17", "42 * 70 - 50 = 17"]:
            self.assertFalse(split_start(q, first + "\nFINAL: 17"))
        self.assertFalse(split_start("42 * 70 - 50", "42 * 70 = 17\nFINAL: 17"))
        t = "42 * 70 = 12\n42 * 73 = 78\n78 + 12 = 44\n44 - 50 = 90\nFINAL: 90"
        self.assertEqual(branch_reward(q, t, 3016), stop_reward(q, t, 3016))

    def test_sampling_likelihood_and_gradient_match_explicit_policy(self):
        bias = FirstProductBias(TinyTokenizer(), 6.)
        tokens = torch.tensor([[4, 2, 12, 11, 7, 0, 13, 11, 10],
                               [4, 2, 12, 11, 7, 3, 14, 2, 10],
                               [4, 2, 12, 11, 7, 0, 13, 11, 10]])
        active = [True, True, False]
        logits = torch.randn(3, 9, 15, generator=torch.Generator().manual_seed(9), requires_grad=True)
        ref = logits.detach().clone().requires_grad_()
        ordinary = logits.log_softmax(-1).gather(2, tokens[:, :, None]).squeeze(2)
        actual = bias.logps(logits, tokens, ordinary, active)
        parts = []
        for i in range(tokens.shape[1]):
            modified = bias.processor(active, 0, tokens[:, :i], ref[:, i, :])
            parts.append(modified.log_softmax(-1).gather(1, tokens[:, i:i + 1]))
        expected = torch.cat(parts, 1)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(logits.grad, ref.grad)
