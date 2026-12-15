import sys
import unittest
from pathlib import Path
a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a/"tools"), str(a/"project2_starterkit")]
from opening_signal import split_premium
from tens_place_reward import materially_demoted, place_reward, unscaled_pair


class TensPlace(unittest.TestCase):
    def test_source_digits_and_shared_factor_only(self):
        q = "21 * 27 - 73"
        malformed = "2 * 21 = 777\n21 * 7 = 91\n777 + 91 = 9\nFINAL: 19"
        self.assertTrue(unscaled_pair(q, malformed))
        self.assertEqual(place_reward(q, malformed, 494), -0.75)
        exact = malformed.replace("FINAL: 19", "FINAL: 494")
        self.assertEqual(place_reward(q, exact, 494), split_premium(q, exact, 494))
        self.assertFalse(unscaled_pair(q, malformed.replace("21 * 7", "27 * 7")))
        self.assertFalse(unscaled_pair(q, malformed.replace("2 * 21", "20 * 21")))
        self.assertFalse(unscaled_pair(q, malformed.replace("FINAL:", "21 * 20 = 2\nFINAL:")))

    def test_shared_digits_zero_ones_and_non_target(self):
        self.assertFalse(unscaled_pair("21 * 77 - 73", "21 * 7 = 5\n21 * 70 = 4\nFINAL: 9"))
        self.assertFalse(unscaled_pair("21 * 77 - 73", "21 * 7 = 5\nFINAL: 9"))
        self.assertTrue(unscaled_pair("21 * 77 - 73", "21 * 7 = 5\n21 * 7 = 4\nFINAL: 9"))
        self.assertTrue(unscaled_pair("21 * 70 - 73", "21 * 7 = 5\n21 * 0 = 4\nFINAL: 9"))
        self.assertFalse(unscaled_pair("21 + 73", "21 * 7 = 5\n21 * 3 = 9\nFINAL: 2"))

    def test_material_change_after_normalization(self):
        self.assertFalse(materially_demoted(dict(original=[.2, 1], proposed=[-.75, 1], advantage_change=[-.01, .01])))
        self.assertTrue(materially_demoted(dict(original=[.2, 1], proposed=[-.75, 1], advantage_change=[-.2, .2])))
