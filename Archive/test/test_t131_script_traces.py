"""Tests for T131 to T134: script-written solutions of the training questions, SFT from the frozen base and GRPO
rewarded by the matched prefix of the script's working (course staff clarification of 2026-12-11)."""

from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT), str(Path(__file__).resolve().parent)]

import group_recipes as recipes
import group_workflow as workflow
import script_traces
import test_group_notebooks as notebooks
from reward import INVALID, parse_answer

TRAIN = workflow.read_rows(KIT / "train.csv")
SPLITS = {split: workflow.read_rows(KIT / f"{split}.csv") for split in ("train", "validation", "test")}


class ScriptTraces(unittest.TestCase):
    def test_every_training_trace_ends_in_its_label(self):
        for fmt in script_traces.FORMATS:
            examples, corpus = script_traces.build_examples(TRAIN, fmt)
            self.assertEqual(len(examples), 1800)
            self.assertEqual(set(corpus["by_template"].values()), {300})
            labels = {row["id"]: int(row["answer"]) for row in TRAIN}
            for item in examples:
                self.assertEqual(parse_answer(item["completion"]), labels[item["id"]])
                self.assertEqual(item["completion"].count("FINAL:"), 1)

    def test_every_written_equation_holds(self):
        # The script's own lines must be right; `a = b + c` and chained `x = y + z = w` lines are checked piecewise.
        for rows in SPLITS.values():
            for row in rows:
                for fmt in script_traces.FORMATS:
                    for line in script_traces.working(row["expression"], fmt)[0]:
                        sides = [eval(side) for side in line.split("=")]
                        self.assertEqual(len(set(sides)), 1, line)

    def test_examples_of_each_template(self):
        trace = script_traces.trace
        self.assertEqual(trace("78 * 97 - 68"), "78 * 90 = 6300 + 720 = 7020\n78 * 7 = 490 + 56 = 546\n"
                         "7020 + 546 = 7566\n7566 = 7400 + 166\n166 - 68 = 98\n7400 + 98 = 7498\nFINAL: 7498")
        self.assertEqual(trace("78 * 97 - 68", "single-subtract"), "78 * 90 = 6300 + 720 = 7020\n"
                         "78 * 7 = 490 + 56 = 546\n7020 + 546 = 7566\n7566 - 68 = 7498\nFINAL: 7498")
        self.assertEqual(trace("47 * 70 - 90"), "47 * 70 = 2800 + 490 = 3290\n3290 = 3100 + 190\n190 - 90 = 100\n"
                         "3100 + 100 = 3200\nFINAL: 3200")
        self.assertEqual(trace("70 * 97 - 68").split("\n")[:2], ["70 * 90 = 6300", "70 * 7 = 490"])
        self.assertEqual(trace("47 + 38"), "47 + 38 = 85\nFINAL: 85")
        self.assertEqual(trace("83 - 56"), "83 - 56 = 27\nFINAL: 27")
        self.assertEqual(trace("88 * 8"), "88 * 8 = 640 + 64 = 704\nFINAL: 704")
        self.assertEqual(trace("19 + 5 * 5"), "5 * 5 = 25\n19 + 25 = 44\nFINAL: 44")
        self.assertEqual(trace("(52 - 25) * 7"), "52 - 25 = 27\n27 * 7 = 140 + 49 = 189\nFINAL: 189")
        self.assertEqual(trace("(52 - 45) * 7"), "52 - 45 = 7\n7 * 7 = 49\nFINAL: 49")
        self.assertEqual(trace("(52 - 22) * 7"), "52 - 22 = 30\n30 * 7 = 210\nFINAL: 210")

    def test_carry_free_examples(self):
        trace = lambda e: script_traces.trace(e, "carry-free").split("\n")
        self.assertEqual(trace("21 * 62 - 88"), ["21 * 60 = 1200 + 60 = 1260", "21 * 2 = 40 + 2 = 42",
                                                 "1260 + 42 = 1300 + 2 = 1302", "1302 = 1200 + 102", "102 - 88 = 14",
                                                 "1200 + 14 = 1214", "FINAL: 1214"])
        self.assertEqual(trace("31 * 67 - 32")[2:6], ["1860 + 217 = 2060 + 17 = 2077", "2077 = 2000 + 77",
                                                      "77 - 32 = 45", "2000 + 45 = 2045"])  # No borrow needed.
        self.assertEqual(trace("47 * 70 - 90"), ["47 * 70 = 2800 + 490 = 3290", "3290 = 3200 + 90", "90 - 90 = 0",
                                                 "3200 + 0 = 3200", "FINAL: 3200"])
        self.assertEqual(trace("16 * 35 - 83")[2], "480 + 80 = 560")  # A sum whose ones are 0 stays one step.
        self.assertEqual(trace("78 * 97 - 68")[:3], script_traces.trace("78 * 97 - 68").split("\n")[:2]
                         + ["7020 + 546 = 7520 + 46 = 7566"])
        self.assertEqual(trace("57 * 79 - 22")[2], "3990 + 513 = 4490 + 13 = 4503")
        self.assertEqual(trace("72 * 85 - 44")[2], "5760 + 360 = 6060 + 60 = 6120")
        self.assertEqual(trace("70 * 97 - 68")[2], "6300 + 490 = 6700 + 90 = 6790")
        self.assertEqual(trace("40 * 95 - 50")[2:6], ["3600 + 200 = 3800", "3800 = 3700 + 100", "100 - 50 = 50",
                                                      "3700 + 50 = 3750"])  # A round product always borrows.
        self.assertEqual(trace("43 * 73 - 39")[3:6], ["3139 = 3100 + 39", "39 - 39 = 0", "3100 + 0 = 3100"])
        for name in ("78 * 8", "19 + 5 * 5", "(52 - 25) * 7", "47 + 38"):  # Other templates are unchanged.
            self.assertEqual(script_traces.trace(name, "carry-free"), script_traces.trace(name))

    def test_carry_free_last_addition_only_fills_in_two_digits(self):
        hard = [row for rows in SPLITS.values() for row in rows
                if script_traces.template(row["expression"]) == script_traces.HARD_TEMPLATE]
        borrowed = 0
        for row in hard:
            lines = script_traces.working(row["expression"], "carry-free")[0]
            split, subtract, last = lines[-3:]
            high, low = (int(x) for x in split.split(" = ")[1].split(" + "))
            difference = int(subtract.split(" = ")[1])
            self.assertEqual(high % 100, 0, row["expression"])
            self.assertTrue(0 <= difference < 100, row["expression"])
            self.assertEqual(last, f"{high} + {difference} = {high + difference}")
            borrowed += low >= 100
            if len(lines) == 6:  # The partial products' sum: the second product's leading place first, then the rest.
                parts = lines[2].split(" = ")
                left, right = (int(x) for x in parts[0].split(" + "))
                if len(parts) == 3:
                    first, rest = (int(x) for x in parts[1].split(" + "))
                    place = 100 if right >= 100 else 10
                    self.assertEqual((first - left) % place, 0, lines[2])
                    self.assertTrue(0 < rest < place, lines[2])
                else:
                    self.assertEqual(right % (100 if right >= 100 else 10), 0, lines[2])
        self.assertTrue(0 < borrowed < len(hard))
        train = [row for row in TRAIN if script_traces.template(row["expression"]) == script_traces.HARD_TEMPLATE]
        needed = sum(int(r["expression"].split()[0]) * int(r["expression"].split()[2]) % 100
                     < int(r["expression"].split()[4]) for r in train)
        self.assertEqual(needed, 175)  # 125 of the 300 training questions need no borrow.

    def test_carry_free_shape_checks_the_branch(self):
        fmt = "carry-free"
        for expression in ("31 * 67 - 32", "21 * 62 - 88"):
            right = script_traces.trace(expression, fmt)
            self.assertTrue(script_traces.in_shape(expression, right, fmt))
            lines = right.split("\n")
            a, b, c = (int(x) for x in expression.replace("*", "").replace("-", "").split())
            product = a * b
            other = (product // 100 - 1) * 100 if product % 100 >= c else product // 100 * 100  # The other branch.
            low = product - other
            wrong = "\n".join(lines[:3] + [f"{product} = {other} + {low}", f"{low} - {c} = {low - c}",
                                           f"{other} + {low - c} = {product - c}", f"FINAL: {product - c}"])
            self.assertFalse(script_traces.in_shape(expression, wrong, fmt), expression)
        # A slip in the product earlier on still counts in shape when the branch follows the written product.
        slipped = script_traces.trace("21 * 62 - 88", fmt).replace("1302", "1202").replace("1200 + 102", "1100 + 102")
        self.assertTrue(script_traces.in_shape("21 * 62 - 88", slipped, fmt))
        self.assertTrue(script_traces.borrows("21 * 62 - 88"))
        self.assertFalse(script_traces.borrows("31 * 67 - 32"))

    def test_addition_digit_weights(self):
        text = script_traces.trace("78 * 97 - 68")
        weights = script_traces.addition_digit_weights(text)
        self.assertEqual(len(weights), len(text))
        marked = {}
        for line_start, line in zip([0] + [i + 1 for i, c in enumerate(text) if c == "\n"], text.split("\n")):
            marked[line] = "".join(c for i, c in enumerate(line) if weights[line_start + i] > 1)
        # Hundreds and thousands digits of every addition result; never a product, a difference or an operand.
        self.assertEqual(marked, {"78 * 90 = 6300 + 720 = 7020": "70", "78 * 7 = 490 + 56 = 546": "5",
                                  "7020 + 546 = 7566": "75", "7566 = 7400 + 166": "", "166 - 68 = 98": "",
                                  "7400 + 98 = 7498": "74", "FINAL: 7498": ""})
        self.assertEqual(set(weights), {1.0, script_traces.DIGIT_WEIGHT})
        self.assertEqual(sum(sum(w > 1 for w in script_traces.addition_digit_weights(script_traces.trace(r["expression"])))
                             for r in TRAIN), 2327)
        self.assertEqual(set(script_traces.addition_digit_weights(script_traces.trace("5 * 5 + 19".replace(
            "5 * 5 + 19", "19 + 5 * 5")))), {1.0})

    def test_per_token_weights_reach_the_loss(self):
        import torch
        import group_model

        class CharTokenizer:
            eos_token_id = 0
            pad_token_id = 0

            def apply_chat_template(self, prompt, tokenize, add_generation_prompt):
                return [7, 8, 9]

            def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
                out = {"input_ids": [ord(c) for c in text]}
                if return_offsets_mapping:
                    out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
                return out

        text = script_traces.trace("78 * 97 - 68")
        char = script_traces.addition_digit_weights(text)
        example = group_model.sft_example(CharTokenizer(), "prompt", text, char)
        self.assertEqual(example["target_weight"], [0.0] * 3 + char + [1.0])
        plain = group_model.sft_example(CharTokenizer(), "prompt", text)
        self.assertNotIn("target_weight", plain)
        self.assertEqual(plain["input_ids"], example["input_ids"])
        short = group_model.sft_example(CharTokenizer(), "prompt", "1 + 2 = 3", [1.0] * 9)
        batch = group_model.sft_batch([example, short], 0)
        self.assertEqual(tuple(batch["target_weight"].shape), tuple(batch["labels"].shape))
        self.assertEqual(batch["target_weight"][1, len(short["input_ids"]):].abs().sum().item(), 0)
        logits = torch.randn(*batch["labels"].shape, 200)
        labels = batch["labels"].clamp(max=199).masked_fill(batch["labels"].eq(-100), -100)
        total = group_model.weighted_target_count({"labels": labels, "target_weight": batch["target_weight"]})
        loss = group_model.weighted_causal_loss(logits, labels, batch["target_weight"], total)
        targets, weights = labels[:, 1:], batch["target_weight"][:, 1:]
        terms = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 200), targets.reshape(-1),
                                                  ignore_index=-100, reduction="none").reshape(targets.shape)
        expected = (terms * weights * targets.ne(-100)).sum() / (weights * targets.ne(-100)).sum()
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)
        # One weight per example still broadcasts as before.
        scalar = torch.tensor([2.0, 1.0])
        self.assertEqual(group_model.target_weights(labels, scalar).shape, targets.shape)

    def test_digit_weights_with_the_qwen_tokenizer(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        found = sorted(Path(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"))
                       .glob("snapshots/*/tokenizer.json"))
        if not found:
            self.skipTest("the Qwen2.5-0.5B-Instruct tokenizer is not cached")
        import group_model
        tok = AutoTokenizer.from_pretrained(str(found[0].parent))
        prompt = [{"role": "user", "content": "x"}]
        weighted = 0
        for row in TRAIN:
            text = script_traces.trace(row["expression"])
            example = group_model.sft_example(tok, prompt, text, script_traces.addition_digit_weights(text))
            self.assertEqual(example["input_ids"], group_model.sft_example(tok, prompt, text)["input_ids"])
            weighted += sum(w > 1 for w in example["target_weight"])
        self.assertEqual(weighted, 2327)  # Qwen writes one token per digit: every weighted digit is its own token.

    def test_carry_free_reward_prefers_the_right_branch(self):
        expression, gold, fmt = "31 * 67 - 32", 2045, "carry-free"
        exact = script_traces.trace(expression, fmt)
        self.assertEqual(script_traces.reward(expression, exact, gold, fmt), 1.0)
        lines = exact.split("\n")
        borrowed = "\n".join(lines[:3] + ["2077 = 1900 + 177", "177 - 32 = 145", "1900 + 145 = 2045", "FINAL: 2045"])
        self.assertAlmostEqual(script_traces.reward(expression, borrowed, gold, fmt), 0.5 + 0.3 * 3 / 6)
        unsplit = script_traces.trace(expression)  # borrow-hundred: the sum line already differs.
        self.assertAlmostEqual(script_traces.reward(expression, unsplit, gold, fmt), 0.5 + 0.3 * 2 / 6)

    def test_carry_free_adoption_counts_each_branch(self):
        import tempfile
        rows = [r for r in SPLITS["validation"] if script_traces.template(r["expression"]) == script_traces.HARD_TEMPLATE]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "traces.jsonl"
            # Every completion written as borrow-hundred: right on the borrow branch, wrong on the other.
            path.write_text("".join(json.dumps({"id": r["id"], "completion": script_traces.trace(r["expression"])})
                                    + "\n" for r in rows))
            table = script_traces.adoption(rows, path, "carry-free")
            plain = script_traces.adoption(rows, path, "borrow-hundred")
        branches = table["branches"]
        need = sum(script_traces.borrows(r["expression"]) for r in rows)
        self.assertEqual((branches["borrow"]["rows"], branches["no_borrow"]["rows"]), (need, len(rows) - need))
        self.assertEqual(branches["no_borrow"]["in_shape"], 0)
        self.assertEqual((need, len(rows) - need), (27, 23))
        self.assertNotIn("branches", plain)

    def test_only_training_rows_become_examples(self):
        with self.assertRaisesRegex(ValueError, "train.csv questions only"):
            script_traces.build_examples(SPLITS["validation"] * 6, "borrow-hundred")
        with self.assertRaisesRegex(ValueError, "differs from the label"):
            script_traces.build_examples([{**row, "answer": str(int(row["answer"]) + 1)} if i == 0 else row
                                          for i, row in enumerate(TRAIN)], "borrow-hundred")

    def test_targets_fit_the_token_budget(self):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest("tokenizers is not installed")
        found = sorted(Path(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"))
                       .glob("snapshots/*/tokenizer.json"))
        if not found:
            self.skipTest("the Qwen2.5-0.5B-Instruct tokenizer is not cached")
        tok = Tokenizer.from_file(str(found[0]))
        longest = {}
        for rows in SPLITS.values():
            for row in rows:
                for fmt in script_traces.FORMATS:
                    tokens = len(tok.encode(script_traces.trace(row["expression"], fmt), add_special_tokens=False).ids) + 1
                    longest[fmt] = max(longest.get(fmt, 0), tokens)
        self.assertLessEqual(max(longest.values()), script_traces.MAX_TARGET_TOKENS)
        self.assertEqual(longest, {"borrow-hundred": 113, "single-subtract": 83, "carry-free": 121})


class ScriptReward(unittest.TestCase):
    EXPRESSION, GOLD = "78 * 97 - 68", 7498

    def score(self, text, fmt="borrow-hundred"):
        return script_traces.reward(self.EXPRESSION, text, self.GOLD, fmt)

    def test_rewards_order_exact_over_other_correct_over_wrong(self):
        exact = script_traces.trace(self.EXPRESSION)
        lines = exact.split("\n")
        self.assertEqual(self.score(exact), 1.0)
        self.assertEqual(self.score("  " + exact.replace("\n", " \n\n")), 1.0)  # Stripped lines, blank lines dropped.
        shortcut = "7566 - 68 = 7498\nFINAL: 7498"
        self.assertEqual(self.score(shortcut), 0.5)
        partial = "\n".join(lines[:3] + ["7566 - 68 = 7498", "FINAL: 7498"])
        self.assertAlmostEqual(self.score(partial), 0.5 + 0.3 * 3 / 6)
        extra = "\n".join(lines[:-1] + ["7498 = 7498", "FINAL: 7498"])
        self.assertAlmostEqual(self.score(extra), 0.8)
        wrong = "\n".join(lines[:4] + ["166 - 68 = 108", "7400 + 108 = 7508", "FINAL: 7508"])
        self.assertAlmostEqual(self.score(wrong), 0.35 * 4 / 6)
        self.assertEqual(self.score("\n".join(lines[:-1])), 0.0)  # Unparsed (truncated) completions earn nothing.
        self.assertEqual(self.score("7566 - 68 = 7498\nFINAL: 7498", "single-subtract"), 0.5)
        best_wrong = max(self.score(wrong), 0.35)
        self.assertLess(best_wrong, 0.5)

    def test_the_final_line_as_the_course_parser_reads_it(self):
        exact = script_traces.trace(self.EXPRESSION)
        working = exact.rsplit("\n", 1)[0]
        self.assertEqual(self.score(exact.replace("FINAL:", "final:")), 1.0)  # The parser reads `FINAL` in any case.
        self.assertEqual(self.score(exact.replace("\n", "\r\n")), 1.0)
        for unread in (working, working + "\nFINAL: 7498.0", exact + "\nFINAL: 7498"):
            self.assertEqual(parse_answer(unread), INVALID)
            self.assertEqual(self.score(unread), 0.0)
            self.assertFalse(script_traces.in_shape(self.EXPRESSION, unread, "borrow-hundred"))
        self.assertAlmostEqual(self.score(working + "\nFINAL: 7499"), 0.35)  # Right working, wrong answer.

    def test_adoption_counts_unparsed_completions_apart(self):
        from tempfile import TemporaryDirectory
        row = next(r for r in SPLITS["validation"] if recipes.template_of(r["expression"]) == "DD * DD - DD")
        exact = script_traces.trace(row["expression"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            items = [exact, exact.rsplit("\n", 1)[0], "FINAL: 1"]
            path.write_text("".join(json.dumps({"id": row["id"], "completion": text}) + "\n" for text in items))
            table = script_traces.adoption([row], path, "borrow-hundred")
        self.assertEqual(table["by_template"]["DD * DD - DD"], {"rows": 3, "in_shape": 1, "exact": 1, "invalid": 1})
        self.assertEqual((table["hard_in_shape"], table["invalid"]), (1, 1))

    def test_shape_ignores_values(self):
        exact = script_traces.trace(self.EXPRESSION)
        slipped = exact.replace("7566", "7576")
        self.assertTrue(script_traces.in_shape(self.EXPRESSION, slipped, "borrow-hundred"))
        self.assertFalse(script_traces.in_shape(self.EXPRESSION, "7566 - 68 = 7498\nFINAL: 7498", "borrow-hundred"))
        self.assertFalse(script_traces.in_shape(self.EXPRESSION, exact, "single-subtract"))

    def test_the_grpo_reward_hook_scores_groups_with_the_script(self):
        settings = recipes.recipe("T131")
        rows = [{"train_id": row["id"], "prompt": "p", "answer": row["answer"], "expression": row["expression"],
                 "difficulty": row["difficulty"]} for row in TRAIN]
        tracker = recipes.TrainingGroups(rows, settings, 42)
        tracker.step_arm = recipes.STEP_ARMS["reference"]
        tracker.standalone = {}
        tracker.prefix_sampler = None
        row = next(r for r in TRAIN if recipes.template_of(r["expression"]) == "DD * DD - DD"
                   and not r["expression"].split(" - ")[0].endswith("0"))  # Both partial products are written.
        exact = script_traces.trace(row["expression"])
        lines = exact.split("\n")
        product = lines[2].split(" = ")[1]
        shortcut = f"{product} - {row['expression'].split(' - ')[1]} = {row['answer']}\nFINAL: {row['answer']}"
        wrong = "\n".join(lines[:-1] + [f"FINAL: {int(row['answer']) + 1}"])
        texts = [exact] * 6 + [shortcut] * 4 + [wrong] * 2 + ["FINAL: 1"] * 2 + [lines[0]] * 2
        scores = tracker.score([[{"content": t}] for t in texts], [[0] * 10] * 16, [row["answer"]] * 16,
                               [row["id"]] * 16)
        k = len(lines) - 1
        for got, expected in zip(scores, [1.0] * 6 + [0.5] * 4 + [0.35] * 2 + [0.0] * 2 + [0.0] * 2, strict=True):
            self.assertAlmostEqual(got, expected)
        self.assertEqual(tracker.records[-1]["script_exact"], 6)
        self.assertEqual([d["reward"] for d in tracker.records[-1]["draws"]], scores)
        self.assertEqual(k, 6)
        # T132 scores against its own single-subtraction solution: T131's working is a different route there.
        single = recipes.TrainingGroups(rows, recipes.recipe("T132"), 42)
        single.step_arm, single.standalone, single.prefix_sampler = recipes.STEP_ARMS["reference"], {}, None
        own = script_traces.trace(row["expression"], "single-subtract")
        scores = single.score([[{"content": t}] for t in [own] * 8 + [exact] * 8], [[0] * 10] * 16,
                              [row["answer"]] * 16, [row["id"]] * 16)
        self.assertEqual(scores[:8], [1.0] * 8)
        self.assertAlmostEqual(scores[8], 0.5 + 0.3 * 3 / 4)

    def test_script_rewards_reach_the_worker_with_expressions(self):
        # The worker adds each row's expression to the GRPO items only under a step arm (group_model.grpo_trainer).
        for task, change in recipes.CHANGES.items():
            if change.get("reward") in recipes.SCRIPT_REWARDS:
                self.assertIn(task, recipes.REFERENCE_REWARD_TASKS)
                self.assertEqual(recipes.SCRIPT_REWARDS[change["reward"]], recipes.SCRIPT_TRACE_TASKS[task])


class ScriptRecipes(unittest.TestCase):
    def test_registration(self):
        for task, fmt, reward in (("T131", "borrow-hundred", "script_borrow_hundred"),
                                  ("T132", "single-subtract", "script_single_subtract")):
            settings = recipes.recipe(task)
            self.assertEqual(recipes.SCRIPT_TRACE_TASKS[task], fmt)
            self.assertEqual(recipes.SCRIPT_REWARDS[settings.reward], fmt)
            self.assertEqual((settings.steps, settings.passes, settings.save_every, settings.sft_epochs), (240, 0, 60, 2))
            self.assertEqual((settings.group_size, settings.temperature, settings.lr, settings.beta, settings.scale_rewards),
                             (16, 1.0, 3e-5, 0.0, False))
            self.assertEqual((settings.prompt, settings.pool, settings.training_tokens, settings.greedy_tokens),
                             ("one_step_per_line", "full_all", 128, 128))
            self.assertEqual(settings.trainable_count, 964_608)
            self.assertEqual(recipes.WARM_STARTS[task], "trace_sft")
            for registry in (recipes.SCHEDULED_GRPO_TASKS, recipes.REFERENCE_REWARD_TASKS, recipes.RECIPE_SFT_EPOCHS,
                             recipes.GROUPS["C"]):
                self.assertIn(task, registry)
            for registry in (recipes.SOURCES, recipes.SOURCE_REQUIRED, recipes.SFT_CONTINUATIONS,
                             recipes.FRESH_FROM_SOURCE, recipes.FORMAT_TASKS, recipes.PARENTS):
                self.assertNotIn(task, registry)
            self.assertEqual(recipes.preceding_task(task), "T00")
            self.assertEqual(recipes.controls_for(task), ("T129", "T131", "T132"))

    def test_schedule(self):
        meta, schedule = workflow.script_trace_schedule(TRAIN, 240, 42)
        template = {row["id"]: recipes.template_of(row["expression"]) for row in TRAIN}
        self.assertEqual(len(schedule), 240)
        self.assertTrue(all(len(batch) == 8 == len(set(batch)) for batch in schedule))
        for batch in schedule:
            shapes = Counter(template[key] for key in batch)
            self.assertEqual((shapes["DD * DD - DD"], shapes["DD * D"], shapes["(DD - DD) * D"]), (5, 1, 1))
        counts = Counter(key for batch in schedule for key in batch)
        hard = [key for key in template if template[key] == "DD * DD - DD"]
        self.assertEqual({counts[key] for key in hard}, {4})
        self.assertEqual(max(counts[key] for key in counts if template[key] != "DD * DD - DD"), 1)
        self.assertEqual(meta["distinct_questions"], 300 + 240 * 3)
        self.assertEqual(schedule, workflow.script_trace_schedule(TRAIN, 240, 42)[1])
        self.assertNotEqual(schedule, workflow.script_trace_schedule(TRAIN, 240, 43)[1])

    def test_t133_registration(self):
        settings, t131 = recipes.recipe("T133"), recipes.recipe("T131")
        self.assertEqual((settings.lr, settings.warmup_steps, settings.steps, settings.save_every), (1e-5, 15, 300, 60))
        self.assertEqual(asdict(settings), {**asdict(t131), "lr": 1e-5, "warmup_steps": 15, "steps": 300})
        self.assertEqual(t131.warmup_steps, 0)
        self.assertEqual(recipes.SCRIPT_TRACE_TASKS["T133"], "borrow-hundred")
        self.assertIs(recipes.SFT_SETTINGS["T133"], recipes.SFT_SETTINGS["T131"])
        self.assertEqual(recipes.WARM_STARTS["T133"], "trace_sft")
        for registry in (recipes.SCHEDULED_GRPO_TASKS, recipes.REFERENCE_REWARD_TASKS, recipes.RECIPE_SFT_EPOCHS,
                         recipes.GROUPS["C"]):
            self.assertIn("T133", registry)
        self.assertEqual(recipes.preceding_task("T133"), "T00")
        self.assertEqual(recipes.controls_for("T133"), ("T129", "T131", "T133"))
        self.assertEqual(recipes.SCRIPT_SCHEDULE_SLOTS["T132"], recipes.SCRIPT_SCHEDULE_SLOTS["T131"])

    def test_t131_schedule_reproduces_the_archived_runs(self):
        result = ARCHIVE.parent / "result" / "configs"
        for run, seed in (("12-11-23-57_C_sft-grpo-T131-fromT00-script-traces", 42),
                          ("12-12-01-56_C_sft-grpo-T131-fromT00-traces-seed43", 43)):
            saved = json.loads((result / run / "prompt-schedule.json").read_text())
            self.assertEqual(workflow.script_trace_schedule(TRAIN, 240, seed, recipes.SCRIPT_SCHEDULE_SLOTS["T131"])[1],
                             saved, run)

    def test_t133_schedule_covers_every_training_question(self):
        meta, schedule = workflow.script_trace_schedule(TRAIN, 300, 42, recipes.SCRIPT_SCHEDULE_SLOTS["T133"])
        template = {row["id"]: recipes.template_of(row["expression"]) for row in TRAIN}
        self.assertEqual(len(schedule), 300)
        for batch in schedule:
            self.assertEqual(len(set(batch)), 8)
            shapes = Counter(template[key] for key in batch)
            self.assertEqual(shapes, Counter({"DD * DD - DD": 3, **{t: 1 for t in recipes.TEMPLATES[:5]}}))
        counts = Counter(key for batch in schedule for key in batch)
        self.assertEqual(set(counts), set(template))
        self.assertEqual({counts[k] for k in template if template[k] == "DD * DD - DD"}, {3})
        self.assertEqual({counts[k] for k in template if template[k] != "DD * DD - DD"}, {1})
        self.assertEqual((meta["multiply_subtract_passes"], meta["distinct_questions"]), (3, 1800))
        for bad in ({"DD * D": 8}, {"DD * DD - DD": 4, "DD * D": 1}, {"DD * DD - DD": 4, "DD * D": 4}, {},
                    {"DD * DD - DD": 8, "other": 0}, {"DD * DD - DD": 7, "DD * D": 1, "other": 0}):
            with self.assertRaises(ValueError):
                workflow.script_trace_schedule(TRAIN, 300, 42, bad)
        with self.assertRaises(ValueError):  # 240 updates of 3 do not cover the 300 multiply-subtract evenly.
            workflow.script_trace_schedule(TRAIN, 240, 42, recipes.SCRIPT_SCHEDULE_SLOTS["T133"])

    def test_t134_registration(self):
        settings = recipes.recipe("T134")
        self.assertEqual(asdict(settings), {**asdict(recipes.recipe("T133")), "reward": "script_carry_free"})
        self.assertEqual(recipes.SCRIPT_TRACE_TASKS["T134"], "carry-free")
        self.assertEqual(recipes.SCRIPT_REWARDS[settings.reward], "carry-free")
        self.assertEqual(recipes.SCRIPT_SCHEDULE_SLOTS["T134"], recipes.SCRIPT_SCHEDULE_SLOTS["T133"])
        self.assertEqual(recipes.SFT_SETTINGS["T134"]["epochs"], recipes.SFT_SETTINGS["T131"]["epochs"])
        for registry in (recipes.SCHEDULED_GRPO_TASKS, recipes.REFERENCE_REWARD_TASKS, recipes.RECIPE_SFT_EPOCHS,
                         recipes.GROUPS["C"], recipes.WARM_STARTS):
            self.assertIn("T134", registry)
        self.assertEqual(recipes.controls_for("T134"), ("T129", "T131", "T133", "T134"))
        self.assertEqual(settings.trainable_count, 964_608)

    def test_t135_to_t137_registration(self):
        t131 = asdict(recipes.recipe("T131"))
        self.assertEqual(asdict(recipes.recipe("T135")), {**t131, "sft_epochs": 3})
        self.assertEqual(asdict(recipes.recipe("T136")), t131)
        self.assertEqual(asdict(recipes.recipe("T137")), {**t131, "sft_epochs": 3})
        sft = recipes.SFT_SETTINGS
        self.assertEqual({k: sft["T135"][k] for k in ("scheduler", "warmup_steps", "weight_decay", "lr")},
                         {"scheduler": "cosine", "warmup_steps": 30, "weight_decay": 0.01, "lr": sft["T131"]["lr"]})
        self.assertTrue(sft["T136"]["addition_digit_weights"] and sft["T137"]["addition_digit_weights"])
        self.assertNotIn("addition_digit_weights", sft["T135"])
        self.assertEqual(sft["T137"]["scheduler"], "cosine")
        for task in ("T135", "T136", "T137"):
            self.assertEqual(recipes.SCRIPT_TRACE_TASKS[task], "borrow-hundred")
            self.assertEqual(recipes.SCRIPT_SCHEDULE_SLOTS[task], recipes.SCRIPT_SCHEDULE_SLOTS["T131"])
            for registry in (recipes.SCHEDULED_GRPO_TASKS, recipes.REFERENCE_REWARD_TASKS, recipes.RECIPE_SFT_EPOCHS,
                             recipes.GROUPS["C"], recipes.WARM_STARTS, recipes.SFT_SCREEN_TASKS):
                self.assertIn(task, registry)
            self.assertEqual(recipes.controls_for(task), ("T129", "T131", task))
        # Every SFT before node 11 kept no warm-up and no weight decay, so passing them on changes nothing for it.
        self.assertTrue(all(v.get("warmup_steps", 0) == 0 and "weight_decay" not in v
                            for k, v in sft.items() if k not in ("T135", "T137")))
        self.assertIn("Q34", recipes.RUN_EVALUATIONS)
        self.assertIn("Q34", recipes.GROUPS["F"])

    def test_q32_registration(self):
        self.assertIn("Q32", recipes.GROUPS["F"])
        self.assertIn("Q32", recipes.RUN_EVALUATIONS)
        self.assertIn("Q32", recipes.SOURCE_REQUIRED)
        self.assertEqual((recipes.Q32_SAMPLES, recipes.Q32_SEED), (16, 42))

    def test_grpo_starts_from_the_runs_own_sft_adapter(self):
        import group_model
        self.assertIsNone(group_model.grpo_start_error("grpo", "T131", "checkpoints/T131/sft-adapter"))
        self.assertEqual(group_model.grpo_start_error("grpo", "T131", None), "T131 GRPO starts from its saved adapter")


class ScriptRouting(notebooks.StageRouting):
    """The simulated worker of the notebook tests; its greedy passes write the script's traces when `self.shaped`."""

    def setUp(self):
        super().setUp()
        self.shaped = True
        self.fmt = "borrow-hundred"
        self.truncated = 0

    def worker(self, cmd, config, logs):
        cmd = list(map(str, cmd))
        stage = cmd[cmd.index("-u") + 2]
        super().worker(cmd, config, logs)
        if stage != "predict" or not self.shaped:
            return
        flags = dict(zip(cmd[cmd.index("--kit")::2], cmd[cmd.index("--kit") + 1::2]))
        output = Path(flags["--output"])
        rows = {row["id"]: row for row in workflow.split_rows(KIT, flags["--split"])}
        traces = [json.loads(line) for line in output.with_suffix(".jsonl").read_text().splitlines()]
        with output.with_suffix(".jsonl").open("w") as stream:
            for index, item in enumerate(traces):
                text = script_traces.trace(rows[item["id"]]["expression"], self.fmt).rsplit("FINAL:", 1)[0]
                stream.write(json.dumps({**item, "completion": text + f"FINAL: {item['prediction']}",
                                         "finished": index >= self.truncated}) + "\n")

    def save(self, folder):
        super().save(folder)  # Distinct weights per checkpoint, so Q32 tells the saved adapters apart.
        (folder / "adapter_model.safetensors").write_bytes(f"simulated {folder.parent.name}/{folder.name}".encode())

    def run_t131(self, **kwargs):
        self.correct = lambda flags: True
        return self.task("C", "T131", **kwargs)

    def test_t131_end_to_end(self):
        record = self.run_t131(change="script-traces")
        run = record["run_id"]
        self.assertTrue(run.endswith("_C_sft-grpo-T131-fromT00-script-traces"))
        cfg = self.root / "configs" / run
        corpus = [json.loads(line) for line in (cfg / "sft-examples.jsonl").read_text().splitlines()]
        self.assertEqual([item["completion"] for item in corpus],
                         [script_traces.trace(row["expression"]) for row in TRAIN])
        self.assertEqual(record["sft_corpus"]["format"], "borrow-hundred")
        self.assertEqual(record["sft_settings"]["epochs"], 2)
        self.assertTrue((cfg / "script_traces.py").is_file())
        schedule = json.loads((cfg / "prompt-schedule.json").read_text())
        self.assertEqual(schedule, workflow.script_trace_schedule(TRAIN, 240, 42)[1])
        self.assertEqual(record["format_adoption"]["sft"]["hard_in_shape"], 50)
        self.assertEqual(record["format_adoption"]["final"]["truncated"], 0)
        stages = [stage for stage, *_ in self.stages]
        self.assertEqual(stages[:2], ["sft", "predict"])
        self.assertIn("grpo", stages)
        grpo = next(cmd for stage, _, _, cmd in self.stages if stage == "grpo")
        self.assertEqual(grpo[grpo.index("--step-arm") + 1], "reference")
        self.assertIsNone(next(adapter for stage, _, adapter, _ in self.stages if stage == "sft"))
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0240")
        self.assertEqual(record["status"], "complete")
        # The notebook's follow-ups from the same record: the test export, the training questions, fp32 and fp16.
        for task, change in (("Q01", "greedy-test"), ("Q25", "greedy-train"), ("Q31", "dtype-check")):
            follow = self.task("F", task, expected_parent="T131", source_id=run, change=change)
            self.assertEqual((follow["status"], follow["from_task"]), ("complete", "T131"))
            self.assertTrue(follow["run_id"].endswith(f"_F_prompt-generation-{task}-fromT131-{change}"))

    def test_sft_gate(self):
        self.shaped = False  # Right answers without the script's working: the shape gate stops GRPO.
        with self.assertRaisesRegex(RuntimeError, r"SFT gate not met: SFT-only 300/300 .* in shape 0/50"):
            self.run_t131()
        self.assertNotIn("grpo", [stage for stage, *_ in self.stages])
        self.shaped, self.truncated = True, 1  # One unfinished completion stops it as well.
        with self.assertRaisesRegex(RuntimeError, r"SFT gate not met: .* truncated 1 \(needs 0\)"):
            self.run_t131()
        self.assertNotIn("grpo", [stage for stage, *_ in self.stages])
        self.truncated = 0
        self.correct = lambda flags: False  # In shape but wrong answers: the accuracy gate.
        with self.assertRaisesRegex(RuntimeError, r"SFT gate not met: SFT-only \d/300 \(needs 294\), multiply-subtract in shape 50/50"):
            self.task("C", "T131")
        self.assertNotIn("grpo", [stage for stage, *_ in self.stages])

    def test_t132_end_to_end(self):
        self.fmt = "single-subtract"
        self.correct = lambda flags: True
        record = self.task("C", "T132", change="script-single")
        corpus = [json.loads(line) for line in
                  (self.root / "configs" / record["run_id"] / "sft-examples.jsonl").read_text().splitlines()]
        self.assertEqual([item["completion"] for item in corpus],
                         [script_traces.trace(row["expression"], "single-subtract") for row in TRAIN])
        self.assertEqual((record["format_adoption"]["sft"]["format"], record["format_adoption"]["sft"]["hard_in_shape"]),
                         ("single-subtract", 50))
        self.assertEqual(record["settings"]["reward"], "script_single_subtract")
        self.assertEqual(record["status"], "complete")

    def test_seed_and_overrides(self):
        with self.assertRaisesRegex(ValueError, "seed<n>"):
            self.run_t131(seed=43, change="script-traces")
        with self.assertRaisesRegex(ValueError, "seed<n>"):
            self.run_t131(seed=44, change="traces-seed43")
        with self.assertRaisesRegex(ValueError, "seed<n>"):
            self.run_t131(seed=45, change="traces-seed45")
        with self.assertRaisesRegex(ValueError, "seed<n>"):
            self.run_t131(change="traces-seed44")
        self.assertEqual(self.run_t131(seed=44, change="traces-seed44")["seed"], 44)
        with self.assertRaisesRegex(ValueError, "may be overridden"):
            self.run_t131(parameters={"steps": 100}, change="short-run")
        record = self.run_t131(seed=43, change="traces-seed43")
        self.assertEqual(record["seed"], 43)


    def test_t133_end_to_end(self):
        self.correct = lambda flags: True
        record = self.task("C", "T133", change="stable-grpo")
        self.assertTrue(record["run_id"].endswith("_C_sft-grpo-T133-fromT00-stable-grpo"))
        cfg = self.root / "configs" / record["run_id"]
        corpus = [json.loads(line) for line in (cfg / "sft-examples.jsonl").read_text().splitlines()]
        self.assertEqual([item["completion"] for item in corpus], [script_traces.trace(r["expression"]) for r in TRAIN])
        self.assertEqual(json.loads((cfg / "prompt-schedule.json").read_text()),
                         workflow.script_trace_schedule(TRAIN, 300, 42, recipes.SCRIPT_SCHEDULE_SLOTS["T133"])[1])
        self.assertEqual((record["settings"]["lr"], record["settings"]["warmup_steps"], record["settings"]["steps"]),
                         (1e-5, 15, 300))
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0300")
        self.assertEqual(record["status"], "complete")
        t131 = self.run_t131(change="script-traces")
        self.assertNotIn("warmup_steps", t131["settings"])  # Records without warm-up read as before.

    def test_t134_end_to_end(self):
        self.fmt = "carry-free"
        self.correct = lambda flags: True
        record = self.task("C", "T134", change="carry-free")
        self.assertTrue(record["run_id"].endswith("_C_sft-grpo-T134-fromT00-carry-free"))
        cfg = self.root / "configs" / record["run_id"]
        corpus = [json.loads(line) for line in (cfg / "sft-examples.jsonl").read_text().splitlines()]
        self.assertEqual([item["completion"] for item in corpus],
                         [script_traces.trace(r["expression"], "carry-free") for r in TRAIN])
        self.assertEqual(json.loads((cfg / "prompt-schedule.json").read_text()),
                         workflow.script_trace_schedule(TRAIN, 300, 42, recipes.SCRIPT_SCHEDULE_SLOTS["T134"])[1])
        self.assertEqual((record["format_adoption"]["sft"]["format"], record["format_adoption"]["sft"]["hard_in_shape"]),
                         ("carry-free", 50))
        self.assertEqual((record["settings"]["reward"], record["settings"]["warmup_steps"]), ("script_carry_free", 15))
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0300")
        self.assertEqual(record["status"], "complete")

    def test_t134_sft_gate_checks_each_branch(self):
        self.fmt = "borrow-hundred"  # SFT that borrows always: the no-borrow branch is out of shape.
        self.correct = lambda flags: True
        with self.assertRaisesRegex(RuntimeError, r"no_borrow branch in shape 0/23 \(needs 85%\)"):
            self.task("C", "T134", change="carry-free")
        self.assertNotIn("grpo", [stage for stage, *_ in self.stages])

    def test_sft_screen_stops_before_grpo(self):
        self.correct = lambda flags: True
        record = self.task("C", "T136", seed=43, change="screen-seed43", sft_only=True)
        self.assertTrue(record["run_id"].endswith("_C_sft-grpo-T136-fromT00-screen-seed43"))
        self.assertEqual([stage for stage, *_ in self.stages], ["sft", "predict", "sample"])
        self.assertEqual((record["status"], record["sft_only"]), ("complete", True))
        sample = next(cmd for stage, _, _, cmd in self.stages if stage == "sample")
        self.assertEqual(Path(sample[sample.index("--adapter") + 1]).name, "sft-adapter")
        self.assertEqual(sample[sample.index("--seed") + 1], "42")
        self.assertEqual(list(record["sampled_validation"]["adapters"]), ["sft"])
        saved = json.loads((self.root / "configs" / record["run_id"] / "run.json").read_text())
        self.assertEqual((saved["status"], saved["sft_settings"]["epochs"], saved["sft_only"]), ("complete", 2, True))
        screen = record["run_id"]
        # A screen has no final adapter: it is neither a source of an evaluation nor a control of a full run.
        for task, change in (("Q01", "greedy-test"), ("Q32", "sampled-validation"), ("Q34", "checkpoint-average")):
            with self.assertRaisesRegex(ValueError, "completed GRPO training run"):
                self.task("F", task, source_id=screen, change=change)
        with self.assertRaisesRegex(ValueError, "Invalid comparison"):
            self.task("C", "T136", change="digit-weights", control_ids=[screen])
        with self.assertRaisesRegex(ValueError, "screened by their SFT alone"):
            self.task("C", "T136", change="screen-lr", sft_only=True, parameters={"lr": 1e-5})
        self.assertTrue((self.root / "evaluations/validation" / record["run_id"] / "sampled-validation.json").is_file())
        # A screen does not stop at the GRPO gate: an SFT out of shape is still sampled and recorded.
        self.shaped = False
        record = self.task("C", "T137", change="screen", sft_only=True)
        self.assertEqual((record["status"], record["format_adoption"]["sft"]["hard_in_shape"]), ("complete", 0))
        self.assertEqual(record["sft_settings"]["epochs"], 3)
        with self.assertRaisesRegex(ValueError, "screened by their SFT alone"):
            self.task("C", "T131", change="script-traces", sft_only=True)
        with self.assertRaisesRegex(ValueError, "screened by their SFT alone"):
            self.task("C", "T135", change="screen", sft_only=True,
                      control_ids=["12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus"])

    def test_q34_averages_the_second_half_of_grpo(self):
        import torch
        from safetensors.torch import load_file, save_file

        run = self.run_t131(change="script-traces")["run_id"]
        grpo = self.root / "checkpoints" / run / "grpo"
        config = json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"})
        values = {"step-0025": 9.0, "step-0120": 5.0, "step-0180": 1.0, "step-0240": 3.0}
        for name, value in values.items():
            (grpo / name).mkdir(exist_ok=True)
            save_file({"a": torch.full((2, 3), value, dtype=torch.bfloat16), "b": torch.full((3,), -value)},
                      str(grpo / name / "adapter_model.safetensors"))
            (grpo / name / "adapter_config.json").write_text(config)
        record = self.task("F", "Q34", expected_parent="T131", source_id=run, change="checkpoint-average")
        self.assertTrue(record["run_id"].endswith("_F_prompt-generation-Q34-fromT131-checkpoint-average"))
        self.assertEqual(record["checkpoint_average"]["checkpoints"], ["step-0180", "step-0240"])  # After step 120.
        averaged = load_file(str(self.root / "checkpoints" / record["run_id"] / "averaged/adapter_model.safetensors"))
        self.assertEqual((averaged["a"].dtype, averaged["a"][0, 0].item(), averaged["b"][0].item()),
                         (torch.bfloat16, 2.0, -2.0))
        self.assertEqual([stage for stage, *_ in self.stages], ["predict", "sample"])
        self.assertEqual(list(record["checkpoint_average"]["adapters"]), ["averaged"])
        sources = json.loads((self.root / "checkpoints" / record["run_id"] / "averaged/averaged-from.json").read_text())
        self.assertEqual(sources, [f"checkpoints/{run}/grpo/step-0180", f"checkpoints/{run}/grpo/step-0240"])
        saved = json.loads((self.root / "evaluations/validation" / record["run_id"] / "sampled-validation.json").read_text())
        self.assertEqual((saved["checkpoints"], saved["greedy"]), (["step-0180", "step-0240"], record["checkpoint_average"]["greedy"]))
        self.assertIn("correct", record["checkpoint_average"]["greedy"])
        self.assertEqual(record["status"], "complete")
        for name in ("step-0120", "step-0240"):  # One checkpoint after the middle is not an average.
            import shutil
            shutil.rmtree(grpo / name)
        with self.assertRaisesRegex(ValueError, "fewer than two GRPO checkpoints"):
            self.task("F", "Q34", expected_parent="T131", source_id=run, change="checkpoint-average")

    def test_q32_samples_validation_with_every_saved_adapter(self):
        run = self.run_t131(change="script-traces")["run_id"]
        record = self.task("F", "Q32", expected_parent="T131", source_id=run, change="sampled-validation")
        self.assertTrue(record["run_id"].endswith("_F_prompt-generation-Q32-fromT131-sampled-validation"))
        self.assertEqual(record["status"], "complete")
        samples = [cmd for stage, _, _, cmd in self.stages if stage == "sample"]
        self.assertEqual(len(samples), 3)  # SFT, GRPO step 25 and step 240; the final adapter is step 240's copy.
        for cmd in samples:
            flags = dict(zip(cmd[cmd.index("--kit")::2], cmd[cmd.index("--kit") + 1::2]))
            self.assertEqual((flags["--sample-split"], flags["--samples"], flags["--temperature"], flags["--seed"]),
                             ("validation", "16", "1.0", "42"))
            self.assertNotIn("--pool", flags)
        result = json.loads((self.root / "evaluations/validation" / record["run_id"] / "sampled-validation.json").read_text())
        self.assertEqual(record["sampled_validation"], result)
        adapters = result["adapters"]
        self.assertEqual(list(adapters), ["sft", "grpo-step-0025", "grpo-step-0240", "final"])
        self.assertEqual(adapters["final"]["same_as"], "grpo-step-0240")
        rows = workflow.split_rows(KIT, "validation")
        # The fake sampler answers a third of the questions always and a third half the time.
        expected = sum(1.0 if int(r["id"].split("_")[1]) % 3 == 0 else 0.5 if int(r["id"].split("_")[1]) % 3 == 1
                       else 0.0 for r in rows) / len(rows)
        rates = [1.0 if int(r["id"].split("_")[1]) % 3 == 0 else 0.5 if int(r["id"].split("_")[1]) % 3 == 1 else 0.0
                 for r in rows]
        self.assertAlmostEqual(adapters["sft"]["pass_rate"], expected)
        spread = (sum((x - expected) ** 2 for x in rates) / (len(rates) - 1)) ** 0.5
        self.assertAlmostEqual(adapters["sft"]["standard_error"], spread / len(rates) ** 0.5)
        self.assertEqual(adapters["sft"]["all_correct"], rates.count(1.0))
        self.assertEqual(adapters["sft"]["below_half"], rates.count(0.0))  # A pass rate of exactly one half is not below.
        self.assertEqual(adapters["sft"]["invalid"], 0)
        with self.assertRaises(ValueError):
            self.task("F", "Q32", expected_parent="T131", change="sampled-validation")
        # A source run of another seed samples with the same fixed seed.
        other = self.run_t131(seed=43, change="traces-seed43")["run_id"]
        self.task("F", "Q32", source_id=other, change="sampled-validation")
        seeds = {cmd[cmd.index("--seed") + 1] for stage, _, _, cmd in self.stages if stage == "sample"}
        self.assertEqual(seeds, {"42"})


# The inherited notebook tests run in their own module.
for _name in dir(notebooks.StageRouting):
    if _name.startswith("test_"):
        setattr(ScriptRouting, _name, None)


if __name__ == "__main__":
    unittest.main()
