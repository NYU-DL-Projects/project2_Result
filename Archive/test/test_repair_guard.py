from pathlib import Path
import sys,unittest
a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/'tools'),str(a/'project2_starterkit')]
from observed_result_branches import choose_observed
from repair_guard_training import weights_for_question
from repair_guard_sampling import passed

class RepairGuardTests(unittest.TestCase):
    def test_a_greedy_winner_cannot_be_a_repair(self):
        def ids(t):return [15+int(c) if c.isdigit() else 100+ord(c) for c in t]
        good='9 - 4 = 5\nFINAL: 5';bad='9 - 4 = 6\nFINAL: 4';texts=[good,bad]*4
        g={'texts':texts,'ids':[ids(t) for t in texts]}
        self.assertIsNone(choose_observed(g,5,list(range(15,25)),greedy_ids=ids(good)))
        winner=choose_observed(g,5,list(range(15,25)),greedy_ids=ids(good),greedy_wins=True)
        self.assertEqual(set(winner['choices']),{20,21})
        self.assertIsNone(choose_observed(g,5,list(range(15,25)),greedy_ids=ids(bad),greedy_wins=True))

    def test_repair_weights_match_and_anchor_weight_is_bounded(self):
        raw=[2,2,-2,0]
        a=weights_for_question(raw,True,'repair',6,12)
        self.assertEqual(a,weights_for_question(raw,True,'protected',6,12))
        self.assertEqual(weights_for_question(raw,False,'repair',6,12),[0.]*4)
        b=weights_for_question(raw,False,'protected',6,12)
        self.assertAlmostEqual(sum(b),0)
        self.assertAlmostEqual(12*sum(map(abs,b)),.25*6*sum(map(abs,a)))

    def test_screen_requires_both_types_of_decisions(self):
        base=dict(repairs=6,guards=6,hard_repairs=3,hard_guards=2)
        self.assertTrue(passed(base))
        for k in base:self.assertFalse(passed(dict(base,**{k:base[k]-1})))
