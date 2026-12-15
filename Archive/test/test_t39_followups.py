import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Archive/tools"))
from partial_product_traces import UNIFORM, mixed_schedule, verified
from group_recipes import training_pool


class T39Followups(unittest.TestCase):
    def test_partial_product_rejects_disconnected_or_wrong_work(self):
        row = {"expression": "23 * 47 - 10", "answer": "1071"}
        text = "23 * 40 = 920\n23 * 7 = 161\n920 + 161 = 1081\n1081 - 10 = 1071\nFINAL: 1071"
        self.assertTrue(verified(row, text))
        for old,new in [("23 * 40","46 * 20"), ("920 + 161","921 + 160"),
                        ("23 * 7 = 161","23 * 7 = 162"), ("1071\nFINAL","1070\nFINAL")]:
            self.assertFalse(verified(row,text.replace(old,new)))

    def test_all_reserved_slots_and_holdout_exclusion(self):
        with (ROOT/"Archive/project2_starterkit/train.csv").open() as stream:
            rows=list(csv.DictReader(stream))
        eligible=set(training_pool(rows,"one_step_per_line"))
        groups=ROOT/"result/logs"/UNIFORM/"grpo/groups.jsonl"
        focus,schedule=mixed_schedule([r for r in rows if r["id"] in eligible],groups,42)
        self.assertEqual((len(focus),len(schedule)),(118,374))
        self.assertTrue(all(len(set(batch))==8 and set(batch)<=eligible
                            and len(set(batch)&set(focus))==2 for batch in schedule))
