import sys
from pathlib import Path
import unittest
a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/"tools"),str(a/"project2_starterkit")]
from partial_products import prose_words, prose_penalty, split_credit, split_tier

class PartialProducts(unittest.TestCase):
    def test_symbols_and_marker(self):
        self.assertEqual(prose_words("12 × 70 = 1\n12 \\times 2 = 2\nFINAL: 3"),0)
        self.assertEqual(prose_words("Step one: multiply\nFINAL: 3"),3)
        self.assertEqual(prose_words("FINAL: 3\nFINAL: 3"),1)
        self.assertEqual(prose_words("FINALly 3"),1)
        self.assertEqual(prose_penalty(20),0.55)

    def test_reward_depends_on_written_links(self):
        q="12 * 72 - 93"
        work="12 * 70 = 811\n2 * 12 = 19"
        self.assertEqual(split_tier(q,work),2)
        self.assertEqual(split_credit(q,work+"\n811 + 19 = 1\nFINAL: 1"),(3,0.10))
        self.assertEqual(split_credit(q,work+"\n811 + 19 = 1"),(3,0.025))
        self.assertEqual(split_tier(q,"12 * 70 = 9\n12 * 70 = 9"),1)
        self.assertEqual(split_tier(q,"12 * 7 = 1\n12 * 2 = 2"),1)
        self.assertEqual(split_tier(q,"12 * 7 = 1\n1 * 10 = 2\n12 * 2 = 1"),2)
        self.assertEqual(split_tier("12 * 70 - 93","12 * 70 = 99"),0)
