"""Check the output-only reward and balanced T50 schedule without a model."""
from pathlib import Path
import sys
import unittest

A = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(A / "tools"), str(A / "project2_starterkit")]
from format_grpo import SETTINGS, make_schedule
from group_recipes import TEMPLATES, prompt_for, template_of, training_pool, shaped_group
from group_workflow import read_rows
from verbal_format import score_group


class FormatGRPO(unittest.TestCase):
    def test_rewards_do_not_require_true_intermediates(self):
        texts = ["invalid", "FINAL: 7", "5*2=7\nFINAL: 7",
                 "5*2=3\n3-5=7\nFINAL: 7",
                 "5*2=3\n5*1=9\n3+9=22\n22-5=7\nFINAL: 7",
                 "FINAL: 20"]
        expected = [0, .1, .15, .2, .25, 1.]
        self.assertEqual(score_group(20, texts)[0], expected)
        for dummy in ("17 * 99 - 41", "8 + 3"):
            self.assertEqual(shaped_group("text-format", dummy, 20, texts, None)[0], expected)
        self.assertEqual(score_group(20, [texts[4].replace("3+9", "4+9")])[0], [.15])

    def test_fixed_prompt_and_schedule(self):
        expression = "76 * 92 - 36"
        content = prompt_for(expression, SETTINGS.prompt)[0]["content"]
        self.assertEqual(content.count(expression), 1)
        self.assertNotRegex(content.replace(expression, ""), r"\d|___")
        rows = read_rows(A / "project2_starterkit/train.csv")
        keep = set(training_pool(rows, SETTINGS.prompt))
        rows = [r for r in rows if r["id"] in keep]
        shapes = {r["id"]: template_of(r["expression"]) for r in rows}
        schedule = make_schedule(rows)
        self.assertEqual(len(schedule), 225)
        self.assertEqual(schedule, make_schedule(rows))
        for batch in schedule:
            self.assertEqual(len(set(batch)), 8)
            self.assertEqual(sum(shapes[k] == TEMPLATES[-1] for k in batch), 4)
