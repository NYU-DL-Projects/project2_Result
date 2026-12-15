from pathlib import Path
import sys
import unittest

a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a / "tools"), str(a / "project2_starterkit")]
from place_value import linked_styles


class TestPlaceValue(unittest.TestCase):
    question = '12 * 28 - 16'
    tail = '\n18 + 22 = 31\n31 - 16 = 320\nFINAL: 320'

    def test_direct_and_shifted(self):
        for first, style in [('12 * 20 = 18','tens'), ('12 * 2 = 17\n10 * 17 = 18','shifted'),
                             ('(2 * 12) * 10 = 18','shifted'), ('12 * (2 * 10) = 18','shifted'), ('(12 * 10) * 2 = 18','shifted'),
                             ('12 * 2 * 10 = 17 * 10 = 18', 'shifted')]:
            self.assertEqual(linked_styles(self.question, first+'\n8 * 12 = 22'+self.tail), {style})
        self.assertEqual(linked_styles(self.question, '12 * 20 + 12 * 8\n18 + 22 = 31\n31 - 16 = 320\nFINAL: 320'), {'tens'})

    def test_use_of_scaled_branch_is_required(self):
        tail = '\n12 * 8 = 22'+self.tail
        for first in ('12 * 2 = 18', '12 * 2 = 18\n18 * 10 = 19', '18 * 10 = 18',
                      '12 * 20 = 18\n4 * 3 = 18', '42 * 20 = 18'):
            self.assertFalse(linked_styles(self.question, first+tail))
        text='12 * 20 = 18'+tail
        for old, new in [('8 = 22', '7 = 22'), ('31 - 16', '31 - 17'), ('FINAL: 320','FINAL: 40')]:
            self.assertFalse(linked_styles(self.question,text.replace(old,new)))

    def test_ones_zero_and_unverified_values(self):
        text='12 * 50 = 18\n12 * 0 = 22'+self.tail
        self.assertEqual(linked_styles('12 * 50 - 16',text), {'tens'})
        self.assertEqual(linked_styles(self.question,text.replace('12 * 0', '12 * 8')), {'tens'})
