from pathlib import Path
import sys
_tests_archive=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(_tests_archive/'tools'),str(_tests_archive/'project2_starterkit')]
import unittest
from anchor_credit import correct_example,outcome_branches
from anchor_screen import summarize_anchors


class AnchorBranchTests(unittest.TestCase):
    def test_exact_wrong_branches_and_prefix(self):
        q = "27 * 2"
        texts = ["27 * 2 = 54\nFINAL: 54"] * 6 + ["27 * 2 = 56\nFINAL: 56","27 * 2 = 54FINAL: 54"]
        ids = [[1,2,3,4,5,6]]*6 + [[1,2,9,5], [1,2,3,9,6]]
        d,p = outcome_branches(q,texts,ids,54)
        self.assertEqual(p,[[2,3]]*6+[[2],[3]])
        self.assertEqual(d,[.5]*6+[-1.5,-1.5])
        self.assertEqual(sum(d),0.)
        stats = summarize_anchors([dict(expression=q,answer=54)],[dict(expression=q,texts=texts,sampled_ids=ids)])
        self.assertEqual(stats,dict(material=1,positive=6,negative=2,positions=14,questions=1,
                                    material_templates=["DD * D"]))

    def test_opaque_written_result_and_final_feedback(self):
        q = "17 + 2 * 6"
        self.assertTrue(correct_example(q,"2 * 6 = 999\n17 + 999 = 29\nFINAL: 29",29))
        self.assertFalse(correct_example(q,"FINAL: 29",29))
        self.assertFalse(correct_example("52 * 65 - 37","52 * 65 = 4\nFINAL: 4",4))

    def test_uniform_group_has_no_extra_credit(self):
        texts = ["30 * 2 = 60\nFINAL: 60"] * 8
        ds,ps = outcome_branches("30 * 2",texts,[[7]]*8,60)
        self.assertEqual(ds,[0.]*8)
        self.assertEqual(ps,[[] for _ in range(8)])

    def test_credit_only_at_observed_tokens(self):
        q="27 * 2"
        texts=["27 * 2 = 54\nFINAL: 54"]*4+["27 * 2 = 51\nFINAL: 51"]*4
        self.assertEqual(outcome_branches(q,texts,[[1,2]]*4+[[1,2,3]]*4,54)[0],[0.]*8)
