from pathlib import Path
import sys,unittest
a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/'tools'),str(a/'project2_starterkit')]
from decoder_digit_credit import processed_pair,suppression,mass_by_question,gate
class DecoderCreditTests(unittest.TestCase):
    def test_repeated_digit_can_change_greedy_choice(self):
        raw=[20,21];s=processed_pair(raw,[7,9],[2,9,9],1.1)
        self.assertGreater(raw[1],raw[0]);self.assertLess(s[1],s[0])
        self.assertAlmostEqual(suppression(raw,s),21-21/1.1)
        self.assertEqual(processed_pair([-10,10],[1,2],[1],1.1),[-11,10])
    def test_mass_normalization_and_cap(self):
        rows=[dict(expression=q,measurement=dict(suppression=x)) for q,x in [('a',-3),('b',1),('c',8)]]
        self.assertEqual(mass_by_question(rows,'equal'),dict.fromkeys('abc',1/3))
        self.assertEqual(mass_by_question(rows,'weighted'),dict(a=1/6,b=2/6,c=3/6))
    def test_gate_requires_both_types(self):
        rows=[dict(measurement=dict(suppression=x)) for x in [2]*4+[0]*2]
        self.assertTrue(gate(rows));self.assertFalse(gate(rows[:-1]))
        self.assertFalse(gate(rows[:4]*2))
