"""Check the operand and data-flow requirements for an observable multiplication split."""
from pathlib import Path
import sys
import unittest

archive = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(archive / "tools"), str(archive / "project2_starterkit")]
from linked_surface import written_chain


class LinkedSurfaceTests(unittest.TestCase):
    question = "73 * 78 - 70"
    separate = "70 * 78 = 5460\n3 * 78 = 234\n5460 + 234 = 5694\n5694 - 70 = 5624\nFINAL: 5624"
    inline = "70 * 78 + 3 * 78 = 5460 + 234 = 5694\n5694 - 70 = 5624\nFINAL: 5624"

    def test_either_factor_either_order_and_layout(self):
        self.assertTrue(written_chain(self.question, self.separate))
        self.assertTrue(written_chain(self.question, self.inline))
        right = "73 * 70 = 5110\n8 * 73 = 584\n584 + 5110 = 5694\n5694 - 70 = 5624\nFINAL: 5624"
        self.assertTrue(written_chain(self.question, right))
        reversed_question = "78 * 73 - 70"
        self.assertTrue(written_chain(reversed_question, self.inline))

    def test_digit_must_be_the_whole_operand_of_a_contributing_product(self):
        for false_part in ("13", "30", "8"):
            text = self.separate.replace("3 * 78 =", false_part + " * 78 =")
            with self.subTest(false_part=false_part):
                self.assertTrue(written_chain(self.question, text, require_ones_digit=False))
                self.assertFalse(written_chain(self.question, text))
                self.assertFalse(written_chain(self.question, "3 * 78 = 999\n" + text))
                self.assertFalse(written_chain(self.question, "1 + 2 = 3\n" + text))

    def test_link_to_final_and_distinct_operands(self):
        self.assertFalse(written_chain(self.question, self.separate.replace("5460 + 234", "5460 + 233")))
        self.assertFalse(written_chain(self.question, self.separate.replace("70 * 78", "3 * 78")))
        self.assertFalse(written_chain(self.question, self.separate.replace("FINAL: 5624", "FINAL: 5614")))
        self.assertFalse(written_chain(self.question, "73 * 78 = 5694\n5694 - 70 = 5624\nFINAL: 5624"))

    def test_zero_and_repeated_original_digits(self):
        fake = "4 * 78 = 11\n0 * 78 = 12\n11 + 12 = 7\n7 - 70 = 50\nFINAL: 50"
        self.assertTrue(written_chain("70 * 78 - 70", fake))
        self.assertFalse(written_chain("73 * 78 - 70", fake))
        self.assertTrue(written_chain("77 * 77 - 70", fake.replace("78", "77").replace("0 * 77", "7 * 77")))

    def test_output_shape_does_not_grade_intermediate_arithmetic(self):
        self.assertTrue(written_chain(self.question, "3 * 78 = 4\n91 * 78 = 5\n4 + 5 = 7\n7 - 70 = 50\nFINAL: 50"))

    def test_adjacent_partial_product_sum(self):
        prefix = "78 * (70 + 3) = 78 * 70 + 78 * 3"
        tail = "\n14 - 70 = 5624\nFINAL: 5624"
        for first_line in (prefix, "78 * 70 + 78 * 3"):
            # The displayed product values and sum are deliberately arbitrary.
            self.assertTrue(written_chain(self.question, first_line + "\n11 + 12 = 14" + tail))
        self.assertTrue(written_chain(self.question,
            r"\[ " + prefix + r" \]" + "\n" + r"\[ = 11 + 12 \]" + "\n= 14" + tail))

    def test_adjacent_bridge_requires_an_unbroken_pair_and_the_original_final_link(self):
        start = "78 * (70 + 3) = 78 * 70 + 78 * 3\n"
        end = "11 + 12 = 14\n14 - 70 = 5624\nFINAL: 5624"
        for gap in ("\n", "another calculation\n", "8 + 9 = 17\n", "unparsed = ?\n"):
            self.assertFalse(written_chain(self.question, start + gap + end))
            self.assertFalse(written_chain(self.question, start + gap + "= 11 + 12\n= 14\n14 - 70 = 5624\nFINAL: 5624"))
        for before, after in (("78 * 3\n", "78 * 13\n"), ("78 * 70", "79 * 70"),
                              ("11 + 12", "11 + 11"), ("14 - 70", "15 - 70"),
                              ("14 - 70", "14 - 71"), ("FINAL: 5624", "FINAL: 1234")):
            self.assertFalse(written_chain(self.question, (start + end).replace(before, after)))


if __name__ == "__main__":
    unittest.main()
