import json
import sys
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from carry_continuation import schedule_for, two_true_products
from prompt_holdout import CONTROL, PROMPTS, choose


class T40Followups(unittest.TestCase):
    def test_q13_mixed_requires_both_outcomes_after_verified_products(self):
        from frozen_partial_groups import summarize
        from reward import INVALID, parse_answer

        expr = "16 * 69 - 52"
        rows = [{"id": k, "expression": expr, "answer": "1052"} for k in ("a", "b")]
        prefix = "16 * 60 = 960\n16 * 9 = 144\n"
        good, wrong = "FINAL: 1052", "FINAL: 1051"
        draws = []
        for row, completions in zip(rows, ([prefix+good]*7 + [prefix+wrong], [good]*7 + [prefix+wrong])):
            for i, text in enumerate(completions):
                answer = parse_answer(text)
                draws.append(dict(id=row["id"], sample=i, completion=text, prediction=answer, correct=answer == 1052))
        with TemporaryDirectory() as work:
            raw = Path(work) / "completions.jsonl"
            raw.write_text("".join(json.dumps(draw) + "\n" for draw in draws))
            _, counts = summarize(rows, raw, two_true_products, parse_answer, INVALID)
        self.assertEqual(counts["mixed_regardless_of_products"], 2)
        self.assertEqual(counts["primary_mixed_groups"], 1)
        self.assertEqual(counts["verified_wrong_only"], 1)

    def test_partial_product_filter_checks_both_equations(self):
        expression = "16 * 69 - 52"
        self.assertTrue(two_true_products(expression, "69 × 6 = 414\n69 × 10 = 690\nFINAL: 1"))
        self.assertTrue(two_true_products(expression, "16 * 60 = 960\n16 * 9 = 144"))
        for text in ("16 * 60 = 960\n16 * 9 = 146", "16 * 60 = 960", "4 * 10 = 40\n4 * 3 = 12"):
            self.assertFalse(two_true_products(expression, text))

    def test_selection_requires_gain_and_protects_format_and_multiply_subtract(self):
        def score(total, hard=44, invalid=0):
            return {
                "all": {"correct": total, "invalid": invalid},
                "templates": {"DD * DD - DD": {"correct": hard}},
            }

        for first, second, expected in [
            (score(294), score(296, 43), CONTROL),
            (score(295, 44, 1), score(295), PROMPTS[2]),
            (score(295), score(295), PROMPTS[1]),
        ]:
            self.assertEqual(choose(dict(zip(PROMPTS, (score(293), first, second)))), expected)

    def test_training_schedule_preserves_unique_examples_and_broad_replay(self):
        rows = []
        groups = []
        for i in range(72 + 216):
            key = str(i)
            focused = i < 72
            rows.append(
                {
                    "id": key,
                    "expression": "16 * 69 - 52" if focused else "12 + 13",
                    "answer": "1052" if focused else "25",
                }
            )
            draws = [{"prediction": 0, "completion": "69 * 6 = 414\n69 * 10 = 690"}] if focused else []
            groups.append({"train_id": key, "correct": 4 if focused else 8, "draws": draws})
        focus, schedule = schedule_for(rows, groups)
        self.assertEqual(len(schedule), 36)
        self.assertEqual(sorted(key for batch in schedule for key in batch[:2]), sorted(focus))
        for batch in schedule:
            self.assertEqual(len(set(batch)), 8)
            self.assertTrue(set(batch[2:]).isdisjoint(focus))

    def test_verified_replay_changes_only_the_fifty_hard_examples(self):
        import json
        from group_workflow import read_rows
        from group_recipes import holdout_ids
        from partial_product_traces import verified
        from prompt_holdout import SOURCE
        from verified_replay import replay_data

        root = TOOLS.parents[1]
        original_dir = root / "result/configs" / SOURCE
        path = root / "result/logs" / SOURCE / "grpo/groups.jsonl"
        if not path.exists():
            self.skipTest("T40 rollout evidence not materialized")
        groups = [json.loads(line) for line in path.read_text().splitlines()]
        all_rows = read_rows(root / "Archive/project2_starterkit/train.csv")
        held = set(holdout_ids(all_rows))
        rows = [r for r in all_rows if r["id"] not in held]
        lookup = {r["id"]: r for r in rows}
        old = {
            json.loads(line)["id"] for line in (original_dir / "sft-examples.jsonl").read_text().splitlines()
        }
        focus, _ = schedule_for(rows, groups)
        arms = [replay_data(rows, groups, focus, original_dir, arm) for arm in ("focused", "uniform")]
        hard_sets = []
        for arm in arms:
            self.assertEqual(len(arm), 200)
            hard = arm[3::4]
            hard_ids = {e["id"] for e in hard}
            self.assertEqual(len(hard_ids), 50)
            self.assertTrue(hard_ids.isdisjoint(held | old))
            self.assertTrue(all(verified(lookup[e["id"]], e["completion"]) for e in hard))
            hard_sets.append(hard_ids)
        self.assertTrue(hard_sets[0] <= set(focus))
        self.assertTrue(hard_sets[1].isdisjoint(focus))
        self.assertEqual(
            [e for i, e in enumerate(arms[0]) if i % 4 != 3], [e for i, e in enumerate(arms[1]) if i % 4 != 3]
        )

    def test_split_subtraction_requires_connected_place_values_and_final(self):
        from split_subtraction import verified_split

        row = {"expression": "28 * 51 - 31", "answer": "1397"}
        correct = (
            "28 * 1 = 28\n28 * 50 = 1400\n28 + 1400 = 1428\n1428 - 30 = 1398\n1398 - 1 = 1397\nFINAL: 1397"
        )
        self.assertTrue(verified_split(row, correct))
        self.assertTrue(verified_split(row, correct.replace("*", "×")))
        for bad in (
            correct.replace("1398 - 1", "1400 - 3"),
            correct.replace("28 * 1 = 28", "14 * 2 = 28"),
            correct.replace("30 = 1398", "30 = 1399"),
            correct.replace("FINAL: 1397", "FINAL: 1398"),
            correct.replace("1428 - 30 = 1398\n", ""),
        ):
            self.assertFalse(verified_split(row, bad))
