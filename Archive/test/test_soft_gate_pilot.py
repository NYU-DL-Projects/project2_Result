import json
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
import soft_gate_pilot as pilot


class SoftGatePilotTests(unittest.TestCase):
    def test_outcome_and_syntax_tiers(self):
        q = "21 * 13 - 10"
        examples = {
            "Still thinking": 0,
            "21 * 13 = 999": .05,
            "FINAL: 0": .10,
            "5+2=7=8=9=10=11\nFINAL: 0": .15,
            "3*4=999\nFINAL: 0": .20,
            "21*13=999\n999-10=0\nFINAL: 0": .25,
            "21*10=998\n21*3=1\n998+1=999\n999-10=0\nFINAL: 0": .30,
            "FINAL: 263": 1.,
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(pilot.hierarchy(q,text,263),expected)
        self.assertTrue(pilot.measure("3*4=999\nFINAL: 263",263)["worked_exact"])
        self.assertFalse(pilot.measure("FINAL: 263",263)["worked_exact"])

    def test_standalone_bonus_is_independent_of_visible_link_check(self):
        expression = "21 * 13 - 10"
        bare = "21 * 13 = 999\n999 - 10 = 263\nFINAL: 263"
        inline = r"First: \(21 \times 13 = 999\)." + "\n" + r"Then: \(999 - 10 = 263\)." + "\nFINAL: 263"
        for text, expected in [(bare, 1.1), (inline, 1.0), ("FINAL: 263", 1.0),
                               ("1+1=2=3=4=5=6\nFINAL: 263", 1.0)]:
            with self.subTest(text=text):
                self.assertEqual(pilot.hierarchy(expression, text, 263, 1.1), expected)
                self.assertEqual(pilot.hierarchy(expression, text, 263), 1.0)
        for text in (bare, inline):
            self.assertEqual(pilot.visible_work(expression, text), (True, True))
            self.assertLess(pilot.hierarchy(expression, text, 100, 1.1), 1.0)
        self.assertEqual(pilot.visible_work(expression, inline.replace("999 -", "777 -")), (True, False))
        self.assertEqual(pilot.visible_work(expression, "FINAL: 263"), (False, False))

    def test_unique_fresh_rollout_questions(self):
        kit = ARCHIVE / "project2_starterkit"
        rows = pilot.read_rows(kit/"train.csv")
        excluded = set(json.loads((ARCHIVE.parent/"result/configs"/pilot.SOFT/"structure.json").read_text()))
        selected = pilot.select_rows(rows,set(pilot.training_pool(rows,"standard")),excluded)
        ids = {r["id"] for r in selected}
        self.assertEqual(len(ids),120)
        self.assertTrue(ids.isdisjoint(excluded | {r["id"] for r in pilot.split_rows(kit,"holdout")}))
        self.assertTrue(all(pilot.template_of(r["expression"])==pilot.HARD for r in selected))
