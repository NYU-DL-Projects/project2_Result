import sys
from pathlib import Path
import unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/n) for n in ("tools","project2_starterkit")]
from product_branch_credit import measure,written_product_tokens

class ProductCredit(unittest.TestCase):
    def test_location_ignores_result_value(self):
        s="(12 - 10) * 2 = 2 * 2 = 987\nFINAL: 3"
        ids=[int(c) if c.isascii() and c.isdigit() else 20 for c in s]
        self.assertEqual(written_product_tokens(s,ids,list(range(10))),list(range(s.index("987"),s.index("987")+3)))

    def test_only_branch_finals_and_identical_prefix_matter(self):
        g=dict(ids=[[1,2,3],[1,2,4],[2,2,4],[1,2,4]],eligible=[False,False,False,True],
               probe=dict(prefix=[1,2],choices=[3,4],texts=[["nonsense\nFINAL: 5"]*4,["FINAL: 8"]*4]))
        self.assertEqual(measure(g,5),[4,-4,0,0])
        self.assertEqual(measure(g,4),[0,0,0,0])
