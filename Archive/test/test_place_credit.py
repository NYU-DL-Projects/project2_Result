from pathlib import Path
import sys
import unittest
a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/'tools'),str(a/'project2_starterkit')]
from decimal_columns import middle_places
from greedy_tail_credit import late_digit_ordinals
from held_training_odds import contrasts
from written_digit_forks import result_digits


class PlaceCreditTests(unittest.TestCase):
    q="42 * 73 - 50"
    t="42 * 70 = 2940\n42 * 3 = 126\n2940 + 126 = 3066\n3066 - 50 = 3016\nFINAL: 3016"

    def test_same_budget_concentrates_on_character_positions(self):
        wide=late_digit_ordinals(self.t)
        narrow=middle_places(self.t,wide)
        digits=result_digits(self.t)
        self.assertEqual([digits[k][1] for k in narrow],["0","6","0","1"])
        self.assertEqual((len(wide),len(narrow)),(8,4))
        self.assertEqual(middle_places("a = 1",[0]),[])

    def test_shared_prefix_competitor_is_classified_by_terminal_answer(self):
        wrong=self.t.replace("3016","3916")
        groups=[dict(expression=self.q,texts=[self.t]*4+[wrong]*4)]
        probes=contrasts([dict(expression=self.q,answer=3016)],groups)
        self.assertEqual(len(probes),1)
        self.assertEqual((probes[0]['positive_digit'],probes[0]['negative_digit']),('0','9'))
        self.assertEqual(probes[0]['prefix'].splitlines()[-1],'3066 - 50 = 3')
        self.assertEqual((probes[0]['positive_draws'],probes[0]['negative_draws']),(4,4))
