from pathlib import Path
import sys
import unittest

archive=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(archive/"tools"),str(archive/"project2_starterkit")]
from terminal_action import terminal_action,group_actions
from stop_probe import eligible


class TerminalActionTests(unittest.TestCase):
    def action(self,text,gold=96,*,finished=True):
        ids=list(map(ord,text))+([-1] if finished else [])
        decode=lambda xs: "".join(chr(k) for k in xs if k!=-1)
        return terminal_action(text,ids,gold,{-1},decode)

    def test_clean_correct_answer_credits_only_real_end(self):
        text="24 * 4 = 999\nFINAL: 96\n"
        self.assertEqual(self.action(text),(.25,[len(text)]))
        self.assertEqual(self.action(text,finished=False),(0.,[]))
        self.assertEqual(self.action(text,gold=97),(0.,[]))

    def test_target_first_spoiling_content_after_blank_lines(self):
        text="24 * 4 = 96\nFINAL: 96\n \n  FINAL: 96"
        self.assertEqual(self.action(text),(-.75,[text.rindex("FINAL")]))
        self.assertEqual(self.action("FINAL: 96\ntext",finished=False),(-.75,[10]))
        self.assertEqual(self.action("FINAL: 95\nFINAL: 96"),(0.,[]))
        self.assertEqual(self.action("FINAL: 9\nworking"),(0.,[]))
        self.assertEqual(self.action("FINAL: 96.0"),(0.,[]))

    def test_hard_questions_do_not_get_extra_stopping_credit(self):
        self.assertEqual(group_actions("24 * 40 - 12",["FINAL: 96"]*8,[[1]]*8,96,{-1},str),([0.]*8,[[]]*8))

    def test_gate_requires_real_overruns_and_coverage(self):
        source={"clean":150};drift={"material_questions":5,"harmful":8,"material_templates":["a","b"]}
        self.assertTrue(eligible(source,drift))
        self.assertFalse(eligible(source,dict(drift,harmful=7)))
        self.assertFalse(eligible(source,dict(drift,material_templates=["a"])))
