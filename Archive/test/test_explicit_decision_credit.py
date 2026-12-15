from pathlib import Path
import sys
import unittest

archive = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(archive / "tools"), str(archive / "project2_starterkit")]

from explicit_decision_credit import finish_advantages, hit, outcome_counts, qualifies, sites_from_logits
from explicit_decision_sampling import eligible_positions


class ExplicitDigitTests(unittest.TestCase):
    def test_candidates_are_model_ranked_and_grouped_by_written_result(self):
        digits = list(range(15,25))
        odds = [[0,.2,.8]+[0]*7, [0,.8,.2]+[0]*7, [0,.4,.6]+[0]*7]
        selected = sites_from_logits([16,17,16], [(0,5),(1,5),(2,12)], odds, digits)
        self.assertEqual([s["position"] for s in selected],[0,2])
        self.assertEqual([s["alternatives"] for s in selected],[[17],[17]])

    def test_alignment_does_not_evaluate_the_equations(self):
        text = "23 * 40 = 56\nFINAL: 9"
        for changed in (text,text.replace("56","99")):
            ids = [15+int(c) if c.isdigit() else 99 for c in changed]
            self.assertEqual(eligible_positions(ids,changed,list(range(15,25))),[(10,8),(11,8)])

    def test_credit_depends_on_final_outcome(self):
        question = "12 + 34"; label = 46
        chosen = "12 + 34 = 99\nFINAL: 46"
        other = "12 + 34 = 46\nFINAL: 47"
        self.assertTrue(hit(question,chosen,label))
        self.assertFalse(hit(question,other,label))
        pair = [[other]*4,[chosen]*2+[other]*2]
        self.assertTrue(qualifies(outcome_counts(question,pair,label)))
        self.assertFalse(qualifies([1,2]))
        self.assertEqual(finish_advantages(question,pair,label),[-.25]*4+[.75]*2+[-.25]*2)
