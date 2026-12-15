from pathlib import Path
import sys
import unittest

archive = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(archive / "tools"))
from tail_rewards import ARMS, final_rewards


class TailRewardTests(unittest.TestCase):
    def test_exact_and_non_target_groups(self):
        for mode in ARMS:
            for values, target in (([100, 101, 99, None, 500, 150, 100, 100], True),
                                   ([99, 80, None, 1000, 90, 95, 83, 101], False)):
                got=final_rewards(values, 100, None, is_target=target, mode=mode)
                self.assertEqual(got, [float(x==100) for x in values])

    def test_thresholds_and_invalid(self):
        values=[111, 109, 210, 310, 610, 810, -90, None]
        classic = final_rewards(values, 110, None, is_target=True, mode="cap100")
        broad = final_rewards(values, 110, None, is_target=True, mode="cap500")
        smooth = final_rewards(values, 110, None, is_target=True, mode="smooth")
        self.assertEqual(classic, [-.01,-.01,-1,-1,-1,-1,-1,-1])
        self.assertEqual(broad, [-.002,-.002,-.2,-.4,-1,-1,-.4,-1])
        self.assertEqual(smooth[2], -.5)
        self.assertEqual(smooth[3], smooth[6])
        self.assertGreater(smooth[3],smooth[4])
        self.assertGreater(smooth[4],smooth[5])
        self.assertGreater(smooth[5],smooth[7])
        for got in (classic,broad,smooth):
            self.assertEqual(got[0],got[1])
            self.assertTrue(all(-1 <= x < 0 for x in got))

    def test_invalid_only_and_identical_draws(self):
        for mode in ARMS:
            for value in (None, 10000):
                reward=final_rewards([value]*8, 7, None, is_target=True, mode=mode)
                self.assertEqual(len(set(reward)),1)
        with self.assertRaises(ValueError):
            final_rewards([0], 0, None, is_target=True, mode="cap100")

if __name__ == "__main__":unittest.main()
