from pathlib import Path
import sys
import unittest
import torch

a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a/"tools"), str(a/"test")]
from mixed_opening import MixedOpening
from test_branch_odds import Tokenizer


class MixedOpeningTests(unittest.TestCase):
    def test_native_and_guided_sampling_follow_each_draw_after_shuffle(self):
        policy = MixedOpening(Tokenizer(), 2.5)
        example = [[4, 2, 10, 11, 7, 0, 12, 11, 8], [4, 2, 10, 11, 7, 3, 15, 11, 2]]
        ids = torch.tensor(example * 8)
        enabled = [True]*8+[False]*8
        draws = torch.randn(16,9,16,generator=torch.Generator().manual_seed(91),requires_grad=True)
        values = []
        for col in range(ids.shape[1]):
            scores = policy.processor(enabled, 0, ids[:, :col], draws[:, col])
            if col == 5:
                torch.testing.assert_close(scores[4:], draws[4:,col])
                self.assertFalse(torch.equal(scores[:4], draws[:4,col]))
            if col == 6:
                self.assertFalse(torch.equal(scores[4],draws[4,col]))
            values.append(scores.log_softmax(1).gather(1,ids[:,col:col+1]))
        sampled = torch.cat(values,1)
        order = torch.tensor([9,2,7,11,0,5,15,3,14,6,4,1,12,8,10,13])
        alternate = draws.detach().clone().requires_grad_()
        # Mimic two gradient microbatches containing arbitrary shuffled draws.
        for subset in order.chunk(2):
            logits = alternate[subset]
            emitted = ids[subset]
            policy.replay_native = subset % 8 >= 4
            ordinary = logits.log_softmax(-1).gather(2,emitted[:,:,None]).squeeze(2)
            replay = policy.logps(logits,emitted,ordinary,[enabled[r] for r in subset.tolist()])
            torch.testing.assert_close(replay,sampled[subset])
            replay.sum().backward()
        sampled.sum().backward()
        expected = draws.grad.clone()
        expected[:8,5] *= 16
        torch.testing.assert_close(alternate.grad,expected)
        self.assertEqual(policy.audit["replayed_zero_events"],{"guided":4,"native":4})
        self.assertEqual(policy.audit["first_choice_gradient"]["positions"],8)
        self.assertEqual(policy.audit["zero_guided"]["events"],4)
        self.assertEqual(policy.audit["zero_native"]["events"],4)
        self.assertEqual(policy.audit["zero_native"]["sum_native_probability"],
                         policy.audit["zero_native"]["sum_sampling_probability"])
