"""Verify the single-position sampling rule and its shuffled on-policy replay."""
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from mixed_opening import MixedOpening
from one_digit_rival import OneDigitRival
from test_branch_odds import Tokenizer


class RivalTests(unittest.TestCase):
    def test_explores_one_digit_and_preserves_all_other_probabilities(self):
        policy = OneDigitRival(Tokenizer(), 2.5)
        tokens = torch.tensor([[7, 12, 11, 5, 12, 11, 3, 12, 11, 4, 3, 12, 11, 7, 2]] * 8)
        scores = torch.tensor([[5., 2., 1., 0., 0., 0., 0., 0., 0., 0., 1., 0., 2., 1., 0., 0.]] * 8)
        changed = {}
        for col in range(tokens.shape[1]):
            base = MixedOpening.processor(policy, [True] * 8, 0, tokens[:, :col], scores)
            out = policy.processor([True] * 8, 0, tokens[:, :col], scores)
            for slot in (out != base).any(-1).nonzero().flatten().tolist():
                changed.setdefault(slot, []).append(col)
                p, q = base[slot].softmax(-1), out[slot].softmax(-1)
                torch.testing.assert_close(p[2:], q[2:])
                self.assertGreater(q[1], p[1])
                torch.testing.assert_close(q[0].log()-q[1].log(), (p[0].log()-p[1].log())/8)
        self.assertEqual(changed, {2: [9], 6: [10], 7: [13], 3: [14]})
        scores[:, 0] = 20
        self.assertTrue(torch.equal(policy.processor([True] * 8, 0, tokens[:, :9], scores), scores))

    def test_replayed_probabilities_and_gradients_match_sampling(self):
        policy = OneDigitRival(Tokenizer(), 2.5)
        tokens = torch.tensor([[7,12,11,5,12,11,3,12,11,4,3,12,11,7,2]] * 8)
        active = [True] * 7 + [False]
        raw = torch.randn(8, tokens.shape[1], 16, generator=torch.Generator().manual_seed(41),
                          requires_grad=True)
        replay = raw.detach().clone().requires_grad_()
        expected = []
        for col in range(tokens.shape[1]):
            logits = policy.processor(active, 0, tokens[:, :col], raw[:, col])
            expected.append(logits.log_softmax(-1).gather(1, tokens[:, col:col+1]))
        expected = torch.cat(expected, 1)
        for slots in torch.tensor([7, 2, 0, 5, 3, 6, 1, 4]).chunk(2):
            policy.replay_native = slots >= 4
            policy.replay_slot = slots
            local, target = replay[slots], tokens[slots]
            ordinary = local.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            actual = policy.logps(local, target, ordinary, [active[i] for i in slots.tolist()])
            torch.testing.assert_close(actual, expected[slots])
            actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(raw.grad, replay.grad)
