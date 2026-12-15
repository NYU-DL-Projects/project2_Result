"""Check full-support rollout sampling and the log probabilities GRPO replays."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from branch_odds import BranchOdds


class Tokenizer:
    pieces = [str(i) for i in range(10)] + [" *", " ", " =", "=", "*", " -"]

    def encode(self, text, add_special_tokens=False):
        return [self.pieces.index(text)]

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return "".join(self.pieces[i] for i in ids)


class BranchOddsTests(unittest.TestCase):
    def setUp(self):
        self.policy = BranchOdds(Tokenizer(), 2.5)

    def test_recognizes_separate_space_tokens(self):
        self.assertEqual(self.policy.choice([4, 2, 10, 11, 7]), ("zero", 0))
        self.assertEqual(self.policy.choice([4, 2, 11, 14, 11, 7]), ("zero", 0))
        self.assertEqual(self.policy.choice([4, 2, 10, 11, 7, 0]), ("equals", 12))
        self.assertEqual(self.policy.choice([4, 2, 10, 11, 7, 0, 11]), ("equals", 13))
        self.assertIsNone(self.policy.choice([4, 2, 10, 11, 7, 3]))

    def test_generation_and_replay_agree_on_values_and_gradients(self):
        ids = torch.tensor([[4, 2, 10, 11, 7, 0, 12, 11, 8],
                            [4, 2, 10, 11, 7, 3, 15, 11, 2],
                            [4, 2, 10, 11, 7, 0, 12, 11, 9]])
        mask = [True, True, False]
        logits = torch.randn(3, 9, 16, generator=torch.Generator().manual_seed(4), requires_grad=True)
        reference = logits.detach().clone().requires_grad_()
        ordinary = logits.log_softmax(-1).gather(2, ids[:, :, None]).squeeze(2)
        replay = self.policy.logps(logits, ids, ordinary, mask)
        emitted = []
        for col in range(ids.shape[1]):
            transformed = self.policy.processor(mask, 0, ids[:, :col], reference[:, col])
            emitted.append(transformed.log_softmax(-1).gather(1, ids[:, col:col + 1]))
        sampled = torch.cat(emitted, 1)
        torch.testing.assert_close(replay, sampled)
        replay.sum().backward()
        sampled.sum().backward()
        torch.testing.assert_close(logits.grad, reference.grad)
        self.assertEqual(self.policy.audit["zero"]["events"], 2)

    def test_other_tokens_keep_their_relative_weights(self):
        scores = torch.tensor([[0., 32., -1.]])
        adjusted, odds, target = self.policy.adjusted(scores, torch.tensor([0]))
        self.assertAlmostEqual(target.item(), odds.item() / 8 + 2.5, places=6)
        self.assertTrue(torch.equal(scores[:, 1:], adjusted[:, 1:]))
        self.assertGreater(adjusted.softmax(-1)[0, 0].item(), .15)
