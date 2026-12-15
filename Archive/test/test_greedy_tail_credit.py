from pathlib import Path
import sys
import unittest

a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/'tools'),str(a/'project2_starterkit')]
from greedy_tail_credit import late_choices
from written_digit_forks import result_digits


class TerminalFlipTests(unittest.TestCase):
    q="42 * 73 - 50"
    trace="42 * 70 = 2940\n42 * 3 = 126\n2940 + 126 = 3066\n3066 - 50 = 3016\nFINAL: 3016"

    def test_only_last_two_results_receive_outcome_credit(self):
        ds,ps=late_choices(self.q,[self.trace]*8,3016,False)
        expected=[n for n,(prefix,_) in result_digits(self.trace).items() if prefix.count('=') in (3,4)]
        self.assertEqual(ds,[1.]*8)
        self.assertEqual(ps,[expected]*8)
        self.assertEqual(len(expected),8)

    def test_written_numbers_are_opaque(self):
        text=self.trace.replace('2940','9999')
        self.assertEqual(late_choices(self.q,[text]*8,3016,False)[0],[1.]*8)
        wrong=self.trace.replace('3016','3036')
        self.assertEqual(late_choices(self.q,[wrong]*8,3016,True)[0],[-1.]*8)
        self.assertEqual(late_choices(self.q,[wrong]*8,3016,False)[0],[0.]*8)

    def test_direct_or_unknown_baseline_gets_no_extra_credit(self):
        self.assertEqual(late_choices(self.q,["42 * 73 = 3066\nFINAL: 3016"]*8,3016,False)[0],[0.]*8)
        self.assertEqual(late_choices(self.q,[self.trace]*8,3016,None)[0],[0.]*8)
