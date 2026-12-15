import sys
import unittest
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from capped_error_grpo import G, INVALID, WEIGHT, group_rewards, scale_advantages


class CappedErrorRewardTests(unittest.TestCase):
    def test_binary_on_control_other_templates_or_mixed_groups(self):
        for arm, target in [("control", True), ("capped", False)]:
            self.assertEqual(group_rewards(arm, target, [7, INVALID], 8), ([0, 0], False))
        self.assertEqual(group_rewards("capped", True, [8, 7, INVALID], 8), ([1, 0, 0], False))

    def test_cap_and_invalid_in_all_wrong_target(self):
        self.assertEqual(group_rewards("capped", True, [-31, -29, -130, 81, INVALID], -30),
                         ([-0.01, -0.01, -1.0, -1.0, -1.0], True))

    def test_downweight_after_normalization(self):
        import torch
        values = [[0.0, 1.0] * (G // 2), [-0.9, -0.1] * (G // 2), [-1.0] * G]
        r = torch.tensor(values)
        original = ((r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-4)).flatten()
        adjusted = scale_advantages(original, values, [False, True, True])
        self.assertTrue(torch.equal(adjusted[:G], original[:G]))
        self.assertTrue(torch.equal(adjusted[G:2*G], WEIGHT * original[G:2*G]))
        self.assertTrue(torch.equal(adjusted[-G:], torch.zeros(G)))
