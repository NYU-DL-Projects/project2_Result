import sys
import unittest
from pathlib import Path
a=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(a/"tools"),str(a/"project2_starterkit")]
from greedy_rescue import rescue_offsets


Q = "42 * 73 - 15"
def trace(sum_text, end):
    return f"42 * 70 = 111\n42 * 3 = 222\n111 + 222 = {sum_text}\n{sum_text} - 15 = {end}\nFINAL: {end}"


class RescueTests(unittest.TestCase):
    def test_only_matching_wrong_and_linked_rescues(self):
        a, b, c = trace("510", "61"), trace("520", "71"), trace("530", "81")
        group = [a,a,a,b,c,c,"FINAL: 61","FINAL: 71"]
        self.assertEqual(rescue_offsets(Q,group,61,71),[.5,.5,.5,-1.5,0,0,0,0])
        for incumbent in (61, None, 91):
            self.assertEqual(rescue_offsets(Q,group,61,incumbent),[0]*8)

    def test_disjoint_text_prefixes_cannot_get_extra_credit(self):
        a = trace("510","61")
        b = trace("520","71").replace("42 * 70", "42*70")
        self.assertEqual(rescue_offsets(Q,[a]*4+[b]*4,61,71),[0]*8)
