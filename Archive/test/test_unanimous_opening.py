from pathlib import Path
import sys
import unittest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder)
                for folder in ("tools", "project2_starterkit")]
from mixed_opening import MixedOpening
from unanimous_opening import OpeningProbe, UnanimousOpening, opening_pressure
from test_branch_odds import Tokenizer


class BatchTokenizer(Tokenizer):
    def batch_decode(self, ids, **kwargs):
        return [self.decode(row.tolist()) for row in ids]


class OpeningTests(unittest.TestCase):
    def test_forward_identical_and_only_unanimous_opening_gradient_shrinks(self):
        q = "42 * 73 - 16"
        ids = torch.tensor([[4,2,10,11,7,0,12,11,1]] * 16)
        ids[-1,5] = 3
        inputs = [{"expression": q}] * len(ids)
        policy = UnanimousOpening(BatchTokenizer(), 2.5)
        control = MixedOpening(BatchTokenizer(), 2.5)
        weights = policy.opening_weights(inputs, ids)
        self.assertEqual(weights.tolist(), [1] * 8 + [16] * 8)
        self.assertEqual(policy.audit["unanimous_groups_by_update"], [1])
        order = torch.tensor([8,4,9,0,14,6,1,11,15,12,3,5,7,2,13,10])
        ids = ids[order]
        policy.replay_opening_weights = weights[order]
        baseline = torch.randn(16, ids.shape[1], 16, generator=torch.Generator().manual_seed(9),
                               requires_grad=True)
        adjusted = baseline.detach().clone().requires_grad_()
        outputs = []
        for sampler, logits in ((control, baseline), (policy, adjusted)):
            sampler.replay_native = (order % 8) >= 4
            ordinary = logits.log_softmax(-1).gather(-1, ids[:,:,None]).squeeze(-1)
            out = sampler.logps(logits, ids, ordinary, [True] * 16)
            outputs.append(out)
            out.sum().backward()
        torch.testing.assert_close(outputs[0], outputs[1])
        expected = baseline.grad.clone()
        expected[order < 8,5] /= 16
        torch.testing.assert_close(adjusted.grad, expected)

    def test_probe_measures_channel_specific_effect_and_excludes_mixed_prefixes(self):
        policy = OpeningProbe(BatchTokenizer(), 2.5)
        ids = torch.tensor([[4,2,10,11,7]] * 8)
        logits = torch.zeros(8, 16)
        logits[:,0] = 12
        policy.processor([True]*8, 0, ids[:,:0], logits)
        policy.processor([True]*8, 0, ids, logits)
        events = policy.audit["opening_batches"][0]
        self.assertEqual(events[0]["prefix"], [4,2,10,11,7])
        self.assertNotEqual(events[0]["native"], events[0]["sampled"])
        self.assertEqual(events[4]["native"], events[4]["sampled"])
        trace = "42 * 70 = 1\n42 * 3 = 2\n1 + 2 = 3\n3 - 16 = "
        good, bad = [trace + n + "\nFINAL: " + n for n in ("3050","3040")]
        texts = [bad]*4+[good]*4
        value = opening_pressure("42 * 73 - 16", texts, 3050, events)
        self.assertLess(value, 0)
        self.assertAlmostEqual(value, -opening_pressure("42 * 73 - 16", texts[::-1], 3050, events))
        events[0]["prefix"] = [1,2]
        self.assertIsNone(opening_pressure("42 * 73 - 16", texts, 3050, events))
