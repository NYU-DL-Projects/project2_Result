import sys
from pathlib import Path
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("tools", "project2_starterkit")]
from subtraction_forks import subtraction_forks


class SubtractionForks(unittest.TestCase):
    def test_only_literal_first_branch_and_terminal_label(self):
        q = "42 * 73 - 50"
        def trace(tens, total, final):
            return f"42 * 70 = {tens}\n42 * 3 = 127\n{tens} + 127 = {total}\n{total} - 50 = {final}\nFINAL: {final}"
        # Deliberately inconsistent intermediate results still qualify.
        a, b, c = trace(3000,3127,3077), trace(3000,3127,3178), trace(3100,3227,3177)
        _, ordinary, focused, eligible = subtraction_forks(q,[a,b,c,c,a,b,c,c],3077)
        self.assertEqual(eligible, [True,True,False,False]*2)
        self.assertGreater(len(ordinary[0]),1)
        self.assertEqual(len(focused[0]),1)
        self.assertEqual(focused[0], focused[1])
        self.assertEqual(focused[2], ordinary[2])
        self.assertFalse(any(subtraction_forks(q,[a,b]*4,9999)[3]))
        self.assertFalse(any(subtraction_forks(q,[a,c]*4,3077)[3]))
