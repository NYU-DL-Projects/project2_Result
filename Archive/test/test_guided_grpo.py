"""Regression tests for the T81 bonus and guided rollout probabilities."""
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
import torch
from guided_split_grpo import split_reward
from ending_zero_policy import guided_logps
from first_product import FirstProduct


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class GuidedGRPO(unittest.TestCase):
    def test_reward(self):
        q = "12 * 34 - 15"
        # Deliberately inconsistent intermediate values exercise the structural-only rule.
        linked = "12 * 30 = 81\n12 * 4 = 11\n81 + 11 = 72\n72 - 15 = 393\nFINAL: 393"
        self.assertEqual(split_reward(q, linked, 393, 1.1), 1.4)
        checked = linked.replace("72 - 15", "12 * 34 = 72\n72 - 15")
        self.assertEqual(split_reward(q, checked, 393, 1.1), 1.4)
        unlinked = checked.replace("12 * 34 = 72\n72 - 15", "12 * 34 = 71\n71 - 15")
        self.assertLess(split_reward(q, unlinked, 393, 1.1), 1.4)
        self.assertLess(split_reward(q, linked.replace("12 * 30", "12 * 20"), 393, 1.1), 1.4)
        self.assertLess(split_reward(q, linked.replace("81 + 11", "81 + 12"), 393, 1.1), 1.4)
        self.assertLess(split_reward(q, linked, 394, 1.1), 1.0)
        self.assertEqual(split_reward(q, "12 * 34 = 408\n408 - 15 = 393\nFINAL: 393", 393, 1.1), 1.1)
        self.assertEqual(split_reward(q, "FINAL: 393", 393, 1.1), 1.0)

    def test_sampling_and_policy_likelihoods_match(self):
        tokenizer = CharacterTokenizer()
        grammar = FirstProduct(tokenizer, True)
        texts = ["2 * 30 = 18", "12 * 40 = 1"]
        ids = torch.tensor([tokenizer.encode(t) for t in texts])
        logits = torch.randn(2, ids.shape[1], 128, requires_grad=True)
        ordinary = logits.log_softmax(-1).gather(-1, ids[:, :, None]).squeeze(-1)
        got = guided_logps(grammar, logits, ids, ordinary)
        prefix = torch.zeros(2, 3, dtype=torch.long)
        sample = grammar.processor(3)
        for j in range(ids.shape[1]):
            legal = sample(prefix, logits[:, j].detach())
            expected = legal.log_softmax(-1).gather(1, ids[:, j:j+1]).squeeze(1)
            torch.testing.assert_close(got[:, j], expected)
            prefix = torch.cat([prefix, ids[:, j:j+1]], dim=1)
        got.sum().backward()
        self.assertTrue(logits.grad.isfinite().all())
        self.assertEqual(logits.grad[0, texts[0].index("0")].abs().sum().item(), 0)
        self.assertGreater(logits.grad[0, -1].abs().sum().item(), 0)
