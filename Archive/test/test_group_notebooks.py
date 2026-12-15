"""Exercise the notebook directory, experiment variants, saved stages, research policies and samplers."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
from io import StringIO
from importlib import import_module
import json
import os
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
KIT = ARCHIVE / "project2_starterkit"
sys.path.insert(0, str(ARCHIVE / "tools"))
sys.path.insert(0, str(KIT))
import group_recipes as recipes
T65_REVISION = "47a448b53a710f688f99ae1d61ef78405d425257"  # The commit the T65 notebook pins (seed-43 replication; seed 42 ran at 79a90e6).
import group_workflow as workflow
from group_model import completion_length, full_chunk_sampler, masked_kl, training_rows
from reward import INVALID, messages, parse_answer

TRAIN = workflow.read_rows(KIT / "train.csv")
VALIDATION = workflow.read_rows(KIT / "validation.csv")
FROZEN_EVALUATIONS = ("Q00", "Q03", "Q04", "Q05")  # Q tasks that read no saved run.
EXAMPLE = recipes.WORKED_EXAMPLE["id"]
# A test fixture for the T60 collection; the real trace is sampled from T36 on Colab.
T60_FIXTURES = {"train_0565": "22 * 90 = 1980\n22 * 2 = 44\n1980 + 44 = 2024\n2024 - 40 = 1984\nFINAL: 1984"}
# The command-line options of the worker as committed before the research main line (no --dtype, no
# --max-new-tokens, no holdout split, two prompts). Q01 must still export runs saved with it.
OLD_WORKER = """
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo", "predict"])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--task", default="T00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--prompt", choices=["starter", "without_example"], default="starter")
"""

# The first 23 tasks, frozen as they were before the research main line was added.
ORIGINAL_TASKS = ("Q00", "T00", "T02", "T14", "T15", "T16", "T17", "T01", "T04", "T05", "T03", "Q02",
                  "T06", "T07", "T08", "T09", "T10", "T11", "T12", "T13", "T18", "T19", "Q01")
ORIGINAL_DESCRIPTIONS = {
    "Q00": "frozen-greedy", "T00": "grpo-r8", "T01": "qv-r4-a8", "T02": "grpo-900",
    "T03": "sft1-grpo150", "T04": "qkvo-r4-a8", "T05": "qv-r8-a8", "T06": "binary-reward",
    "T07": "length-penalty", "T08": "eight-completions", "T09": "temp-1p1", "T10": "kl-0p01",
    "T11": "easy-first-900", "T12": "hard-weighted", "T13": "mixed-reward-pool",
    "T14": "lr-1e-5", "T15": "cosine", "T16": "accum8-75", "T17": "adafactor",
    "T18": "no-numeric-example", "T19": "rollout-96", "Q02": "sft-only", "Q01": "greedy-test",
}
ORIGINAL_BASE = {
    "sft_epochs": 1,
    "steps": 150, "rank": 8, "alpha": 16, "targets": ("q_proj", "v_proj"), "lr": 2e-5, "scheduler": "linear",
    "optimizer": "adamw_torch", "microbatch": 2, "accumulation": 4, "group_size": 4, "temperature": 0.9,
    "beta": 0.02, "training_tokens": 64, "reward": "starter", "sampling": "shuffled", "prompt": "starter",
    # Fields added later, at the values the original worker hard-coded or inherited from TRL 0.18.1.
    "greedy_tokens": 64, "max_prompt_length": 128, "loss_type": "grpo", "epsilon_high": None,
    "scale_rewards": True, "mask_truncated": False, "pool": "all", "passes": 0, "save_every": 0,
    "mlp_rank": None, "warmup_steps": 0,
}
ORIGINAL_CHANGES = {
    "T00": {}, "T01": {"rank": 4, "alpha": 8}, "T02": {"steps": 900}, "T03": {},
    "T04": {"rank": 4, "alpha": 8, "targets": ("q_proj", "k_proj", "v_proj", "o_proj")}, "T05": {"alpha": 8},
    "T06": {"reward": "correctness"}, "T07": {"reward": "length"}, "T08": {"group_size": 8},
    "T09": {"temperature": 1.1}, "T10": {"beta": 0.01}, "T11": {"sampling": "curriculum", "steps": 900},
    "T12": {"sampling": "hard_weighted"}, "T13": {"sampling": "mixed_reward"}, "T14": {"lr": 1e-5},
    "T15": {"scheduler": "cosine"}, "T16": {"accumulation": 8, "steps": 75}, "T17": {"optimizer": "adafactor"},
    "T18": {"prompt": "without_example"}, "T19": {"training_tokens": 96},
}


class GroupNotebooks(unittest.TestCase):
    def test_weighted_sft_accumulation(self):
        import torch
        from group_model import weighted_causal_loss, weighted_target_count
        from torch.nn.functional import cross_entropy

        torch.manual_seed(42)
        logits = torch.randn(3, 5, 7, requires_grad=True)
        labels = torch.tensor([[-100,-100,1,2,3],[-100,4,5,-100,-100],[-100,-100,-100,2,-100]])
        for weights in (torch.ones(3), torch.tensor([2.,1.,2.])):
            windows = [slice(0, 2), slice(2, 3)]
            total = sum(weighted_target_count({"labels": labels[w], "target_weight": weights[w]}) for w in windows)
            actual = sum(weighted_causal_loss(logits[w], labels[w], weights[w], total) for w in windows)
            expanded = torch.arange(3).repeat_interleave(weights.long())
            expected = cross_entropy(logits[expanded, :-1].reshape(-1, 7), labels[expanded, 1:].reshape(-1))
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                                       torch.autograd.grad(expected, logits)[0])

    def test_t21_matched_rewards(self):
        parent = recipes.recipe("T21", {"prompt": "one_step_per_line"})
        pool = workflow.training_pool(TRAIN, parent.prompt)
        outside = [r for r in TRAIN if r["id"] in pool]
        standalone = {r["expression"]: int(r["answer"]) for r in outside if not recipes.first_operation(r["expression"])}
        self.assertEqual(sum(recipes.first_operation(r["expression"]) in standalone for r in outside), 18)
        for task in recipes.MAIN_REWARD_ARMS:
            self.assertEqual(recipes.recipe(task), parent)
            self.assertEqual(recipes.fit_to_pool(parent, len(pool)).steps, 374)
        texts = ["FINAL: 13", "FINAL: 23", "no answer"]
        def score(arm, expr, gold, draws):
            return recipes.shaped_group(arm, expr, gold, draws, {"8 - 3": 5})[0]
        self.assertEqual(score("starter", "2 + 11", 13, texts), [1, .1, 0])
        self.assertEqual(score("binary", "2 + 11", 13, texts), [1, 0, 0])
        self.assertEqual(score("units", "2 + 11", 13, texts[1:]), [.1, 0])
        self.assertEqual(score("units", "3 + 2 * 5", 13, texts[1:]), [.15, 0])
        self.assertEqual(score("units", "3 + 2 * 5", 13, texts), [1, .1, 0])
        draws = ["8 - 3 = 5\nFINAL: 2", "8 - 3 = 4\nFINAL: 2", "3 - 8 = 5\nFINAL: 2"]
        self.assertEqual(score("order", "(8 - 3) * 2", 10, draws), [.15, .15, .1])
        self.assertEqual(score("provided", "(8 - 3) * 2", 10, draws), [.30, .15, .1])

    def test_new_record_manifests_include_verified_test_submissions(self):
        project = ARCHIVE.parent
        register = (ARCHIVE / "checklist.md").read_text().split("## Submission register", 1)[1]
        # T36 was published before test exports became part of a record release.
        legacy = "12-04-07-52_D_grpo-reward-sampling-T36-fromT21-provided-label"
        for path in sorted((project / "result/manifests").glob("*_winning-adapter.json")):
            manifest = json.loads(path.read_bytes())
            if manifest["run_id"] == legacy:
                continue
            with self.subTest(record=manifest["run_id"]):
                export = manifest["test_submission"]
                self.assertEqual(export["selected_checkpoint"], manifest["selected_checkpoint"])
                csv_path = project / export["path"]
                self.assertEqual(sha256(csv_path.read_bytes()).hexdigest(), export["sha256"])
                self.assertIn(csv_path.name, register)
                self.assertEqual(workflow.audit_predictions(KIT, "test", csv_path),
                                 {"rows": 600, "id_order_and_parser_verified": True})

    def test_notebook_directory_and_fixed_tasks(self):
        checklist = (ARCHIVE / "checklist.md").read_text()
        # The checklist can register an explicitly documentation-only proposal before it has a launcher.
        runnable_rows = "\n".join(
            line for line in checklist.splitlines()
            if " · checklist only · " not in line and "| queued until " not in line
        )
        expected = set(re.findall(r"^\| ([QT]\d+)(?: \(T\d+(?:, T\d+| → T\d+)*\))? \|", runnable_rows, re.M))
        directory = checklist.split("### Group notebooks and direct predecessors", 1)[1].split("\n### ", 1)[0]
        rows = dict(re.findall(r"^\| ([A-Z]) · [^|]+ \| (.+?) \|$", directory, re.M))
        self.assertEqual(set(rows), set(recipes.GROUPS))
        frozen = set((ARCHIVE / "outdate" / "frozen.txt").read_text().split())
        listed = set()
        training_ids = []
        found = set()
        for group, tasks in recipes.GROUPS.items():
            entries = re.findall(r"\[([TQ]\d+) ← ([TQ]\d+)\]\(([^)]+\.ipynb)\)", rows[group])
            self.assertEqual(set(t for t, _, _ in entries), set(tasks))
            older = ARCHIVE / "outdate" / group
            self.assertTrue(older.is_dir())
            for index, (task, parent, relative) in enumerate(entries):
                with self.subTest(group=group, task=task, parent=parent):
                    path = ARCHIVE / relative
                    self.assertNotIn(path, listed)
                    listed.add(path)
                    # Revision of December 9, 2026: nothing more is moved to outdate/. A notebook is there only if it is
                    # listed in outdate/frozen.txt (it may have been moved back); every other one is in Archive/.
                    self.assertIn(path.parent, (ARCHIVE, older))
                    if path.parent == older:
                        self.assertIn(str(path.relative_to(ARCHIVE)), frozen)
                    cells = json.loads(path.read_text())["cells"]
                    config = "".join(cells[1]["source"])
                    values = {}
                    exec(config, {}, values)
                    self.assertEqual((values["GROUP"], values["TASK"], values["PARENT_TASK"]),
                                     (group, task, parent))
                    self.assertNotIn("#@param [", config)
                    call = "".join(cells[6]["source"])
                    feature = values.get("NOTEBOOK_FEATURE", "")
                    stem = recipes.notebook_stem(recipes.GROUP_NAMES[group], task, parent, feature)
                    self.assertEqual(path.name, stem + ".ipynb")
                    if task in ("Q18", "Q19", "Q20", "Q21", "Q22", "Q23", "Q24"):
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        magic, worker = call.split("\n", 1)
                        self.assertTrue(magic.startswith("%%writefile /content/"))
                        compile(worker, path.name, "exec")
                        if task == "Q24":
                            self.assertEqual((parent, feature), ("T67", "first-suffix"))
                            self.assertEqual(worker, (ARCHIVE / "tools/suffix_sampling.py").read_text())
                        if task == "Q23":
                            self.assertEqual((parent, feature), ("T67", "equation-layout"))
                            self.assertEqual(worker, (ARCHIVE / "tools/layout_sampling.py").read_text())
                        if task == "Q22":
                            self.assertEqual((parent, feature), ("T67", "trailing-zero"))
                            self.assertEqual(worker, (ARCHIVE / "tools/trailing_zero.py").read_text())
                        if task == "Q21":
                            self.assertEqual((parent, feature), ("T67", "staged-split"))
                            self.assertEqual(worker, (ARCHIVE / "tools/staged_rollouts.py").read_text())
                        if task == "Q20":
                            self.assertEqual((parent, feature), ("T56", "chains"))
                            self.assertEqual(worker, (ARCHIVE / "tools/frozen_t56_prompt.py").read_text())
                        if task == "Q19":
                            self.assertEqual((parent, feature), ("T56", "products"))
                            self.assertEqual(worker, (ARCHIVE / "tools/frozen_t56_products.py").read_text())
                        found.add(task)
                        continue
                    if task == "T57":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T56", "product", 75))
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        magic, worker = call.split("\n", 1)
                        self.assertEqual(magic, "%%writefile /content/t57_product_credit.py")
                        self.assertEqual(worker, (ARCHIVE / "tools/product_credit.py").read_text())
                        compile(worker, path.name, "exec")
                        found.add(task)
                        continue
                    if task == "T63":
                        training_ids.append(task)
                        self.assertEqual((parent, feature), ("T58", "fresh-hierarchy"))
                        self.assertEqual(recipes.SOURCES[task], ())
                        self.assertEqual((recipes.recipe(task).steps, recipes.recipe(task).sft_epochs), (374, 2))
                        self.assertEqual(call.split("\n",1)[1], (ARCHIVE / "tools/fresh_hierarchy.py").read_text())
                        self.assertFalse(values["WITH_REFERENCE"])
                        self.assertFalse(values["COMPARE_T56"])
                        found.add(task)
                        continue
                    if task == "T62":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T56", "capped-error", 75))
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        magic, worker = call.split("\n", 1)
                        self.assertEqual(magic, "%%writefile /content/t60_capped_error.py")
                        self.assertEqual(worker, (ARCHIVE / "tools/capped_error_grpo.py").read_text())
                        compile(worker, path.name, "exec")
                        found.add(task)
                        continue
                    if task == "T114":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T113", "native-ambiguity", 4))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/wide_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T113":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T107", "factor-overlap", 4))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/product_transfer_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T112":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T109", "sibling-forks", 4))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/sibling_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T111":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T107", "adjacent-digits", 4))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/window_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T110":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T106", "repeat-margin", 6))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/decoder_margin_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T109":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T107", "protect-decisions", 3))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/repair_guard_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T108":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T106", "challenger-digits", 3))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/unresolved_decision_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T107":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T106", "greedy-decisions", 3))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/greedy_decision_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T106":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T104", "confirmed-forks", 3))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/confirmed_fork_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T105":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T104", "product-probe", 39))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/product_probe_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T104":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T103", "subtraction-fork", 39))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/subtraction_fork_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T103":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "adaptive-error", 39))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/adaptive_error_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T102":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "terminal-action", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/terminal_guard_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T101":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "decimal-places", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/place_credit_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T100":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "terminal-flips", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/greedy_tail_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T99":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T95", "anchor-branches", 40))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/anchor_branch_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T98":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "pooled-forks", 66))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/pooled_split_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T97":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "error-exploration", 117))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/missed_equation_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T96":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "greedy-rescues", 64))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/greedy_rescue_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T95":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "unanimous-opening", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/unanimous_credit_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T94":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "single-rival", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/rival_digit_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T93":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T92", "later-digits", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/later_choice_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T92":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T90", "history-forks", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/history_forks_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T91":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T90", "digit-forks", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/fork_credit_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T90":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T89", "linked-outcomes", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/linked_outcome_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T89":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T87", "mixed-opening", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/mixed_place_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T88":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T87", "tens-place", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/place_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T87":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T86", "opening-credit", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/opener_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T86":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T84", "retain-chain", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/retention_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T85":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T84", "branch-odds", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/odds_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T84":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T83", "first-branch", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/branch_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T83":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T82", "stop", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/stop_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T82":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T81", "literal-split", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/literal_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T81":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T67", "guided-split", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/guided_split_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T80":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T67", "q21-hierarchy", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/q21_grpo.py").read_text())
                        found.add(task)
                        continue
                    if task == "T79":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).sft_epochs), ("T67", "split-direct", 2))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/paired_split_sft.py").read_text())
                        found.add(task)
                        continue
                    if task == "T78":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).sft_epochs), ("T67", "reuse-repeat", 2))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/reuse_sft.py").read_text())
                        found.add(task)
                        continue
                    if task == "T77":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T67", "partial-products", 30))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/partial_pilot.py").read_text())
                        found.add(task)
                        continue
                    if task == "T76":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T67", "split-bonus", 60))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/split_trial.py").read_text())
                        found.add(task)
                        continue
                    if task == "T75":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T70", "final-error-tails", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/final_error_tails.py").read_text())
                        found.add(task)
                        continue
                    if task == "T74":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T70", "negative-rivals", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/terminal_rivals.py").read_text())
                        found.add(task)
                        continue
                    if task == "T73":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T70", "target-temperature", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/target_temperature.py").read_text())
                        found.add(task)
                        continue
                    if task == "T72":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T70", "working-digits", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/digit_positions.py").read_text())
                        found.add(task)
                        continue
                    if task == "T71":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T70", "miss-suppression", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/negative_groups.py").read_text())
                        found.add(task)
                        continue
                    if task == "T70":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T62", "token-entropy", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/uncertain_tokens.py").read_text())
                        found.add(task)
                        continue
                    if task == "T69":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T62", "history-baseline", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/history_groups.py").read_text())
                        found.add(task)
                        continue
                    if task == "T68":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T62", "miss-rank", 125))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/ranked_errors.py").read_text())
                        found.add(task)
                        continue
                    if task == "T67":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T66", "error-groups", 60))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/error_groups.py").read_text())
                        found.add(task)
                        continue
                    if task == "T66":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T64", "soft-pilot", 30))
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        self.assertEqual(call.split("\n", 1)[1], (ARCHIVE / "tools/soft_gate_pilot.py").read_text())
                        found.add(task)
                        continue
                    if task == "T64":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).sft_epochs), ("T63", "matched-warmup", 2))
                        self.assertEqual(call.split("\n",1)[1], (ARCHIVE / "tools/matched_warmup.py").read_text())
                        found.add(task)
                        continue
                    if task == "T59":
                        training_ids.append(task)
                        self.assertEqual((parent, feature, recipes.recipe(task).steps), ("T56", "mixed", 0))
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        magic, worker = call.split("\n", 1)
                        self.assertEqual(magic, "%%writefile /content/t59_mixed_expression_sft.py")
                        self.assertEqual(worker, (ARCHIVE / "tools/mixed_expression_sft.py").read_text())
                        compile(worker, path.name, "exec")
                        found.add(task)
                        continue
                    if task == "T58":
                        training_ids.append(task)
                        self.assertEqual(recipes.preceding_task(task), parent)
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        self.assertEqual((recipes.recipe(task).steps, recipes.recipe(task).lr), (150, 1e-5))
                        magic, worker = call.split("\n", 1)
                        self.assertEqual(magic, "%%writefile /content/t58_chained_equations.py")
                        self.assertEqual(worker, (ARCHIVE / "tools/chained_equations.py").read_text())
                        compile(worker, "chained_equations.py", "exec")
                        self.assertIn("t58_chained_equations.py", "".join(cells[7]["source"]))
                        found.add(task)
                        continue
                    if task == "T56":
                        training_ids.append(task)
                        self.assertEqual(recipes.preceding_task(task), parent)
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        self.assertEqual((recipes.recipe(task).steps, recipes.recipe(task).lr), (150, 1e-5))
                        magic, worker = call.split("\n", 1)
                        self.assertEqual(magic, "%%writefile /content/t56_standard_trace.py")
                        self.assertEqual(worker, (ARCHIVE / "tools/standard_trace.py").read_text())
                        compile(worker, "standard_trace.py", "exec")
                        self.assertIn("t56_standard_trace.py", "".join(cells[7]["source"]))
                        found.add(task)
                        continue
                    if "NOTEBOOK_FEATURE" in values and task not in ("Q13", "Q14", "Q15", "Q16", "T48", "T49", "T50", "T51", "T52", "T53"):
                        self.assertIn("notebook_feature=NOTEBOOK_FEATURE", call)
                        self.assertRegex(values.get("CHANGE", ""), r"^(?:[a-z0-9]+(?:-[a-z0-9]+)?)?$")
                    if task.startswith("T"):
                        training_ids.append(task)
                        # T130's notebook finds its source by rebuilding the chain, so its SOURCE_RUN starts empty.
                        self.assertEqual(parent, recipes.preceding_task(task, parent if values.get("SOURCE_RUN") or task == "T130"
                                                                        else None))
                        settings = recipes.recipe(task, values["PARAMETERS"])
                        self.assertLessEqual(settings.trainable_count, 1_000_000)
                    elif task in FROZEN_EVALUATIONS:
                        self.assertEqual(parent, recipes.preceding_task(task))
                        self.assertNotIn("SOURCE_RUN", values)
                    elif values["SOURCE_RUN"] or parent in ORIGINAL_TASKS:
                        # A task added with the research main line may wait for its parent's first run.
                        if values["SOURCE_RUN"] in workflow.LEGACY_T39_RUN_IDS:
                            self.assertEqual(parent, "T39")
                        else:
                            self.assertRegex(values["SOURCE_RUN"], rf"-{parent}-from[TQ]\d+(?:-|$)")
                    if "PARAMETERS" in values:
                        if "NOTEBOOK_FEATURE" not in values:
                            self.assertRegex(values["CHANGE"], r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
                        if values["PARAMETERS"] and "NOTEBOOK_FEATURE" not in values:
                            self.assertNotEqual(values["CHANGE"], recipes.DESCRIPTIONS[task])
                        if task not in ("Q12", "T43", "T44", "T46", "T48", "T49", "T50", "T51", "T52", "T53"):
                            self.assertIn("change=CHANGE, parameters=PARAMETERS", call)
                        if task.startswith("Q"):
                            self.assertLessEqual(set(values["PARAMETERS"]), set(recipes.EVALUATION_PARAMETERS[task]))
                    for cell in cells:
                        if cell["cell_type"] == "code":
                            self.assertEqual(cell["outputs"], [])
                            compile("".join(cell["source"]), path.name, "exec")
                    if task in ("T48", "T49", "T50", "T51", "T52", "T53"):
                        setup = "".join(cells[3]["source"])
                        self.assertIn("str(worker), str(kit)", call)
                        self.assertIn({"T48":"chain_pair.py", "T49":"verbatim_partials.py", "T50":"format_grpo.py", "T51":"format_grpo.py", "T52":"format_grpo.py", "T53":"format_grpo.py"}[task], call)
                        self.assertIn("chain_reward.py", setup)
                        self.assertEqual((parent, values["NOTEBOOK_FEATURE"], settings.steps), {"T48": ("T35", "chain", 150), "T49": ("T48", "verbatim", 300), "T50": ("T48", "format", 225), "T51": ("T48", "mixed", 225), "T52": ("T48", "expanded", 225), "T53": ("T48", "branches", 225)}[task])
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        found.add(task)
                        continue
                    if task in ("Q15", "Q16"):
                        filename, keyword = {"Q15": ("verbal_pilot.py", "worksheet"),
                                             "Q16": ("compact_prompt.py", "compact")}[task]
                        self.assertEqual((parent, feature), ("T48", keyword))
                        self.assertIn(filename, call)
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        found.add(task)
                        continue
                    if task == "Q14":
                        self.assertEqual((parent, values["NOTEBOOK_FEATURE"]), ("T48", "verbal"))
                        self.assertEqual(values["PROMPT"].count("{expression}"), 1)
                        self.assertNotRegex(values["PROMPT"], r"\d|___")
                        self.assertIn("PROMPT.format(expression=expression)", call)
                        self.assertIn("holdout_gate=285", call)
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        found.add(task)
                        continue
                    if task == "Q13":
                        worker = ARCHIVE / "tools/frozen_partial_groups.py"
                        self.assertEqual(values["WORKER_SHA256"], sha256(worker.read_bytes()).hexdigest())
                        self.assertEqual((parent, values["NOTEBOOK_FEATURE"], values["CHANGE"]), ("T40", "partials", "g8"))
                        self.assertEqual(recipes.SOURCES[task], (parent,))
                        self.assertIn("str(worker)", call)
                        found.add(task)
                        continue
                    if (task, parent) == ("Q01", "T40"):
                        script = ARCHIVE.parent / "result/configs" / values["REFERENCE_EXPORT"] / "export.py"
                        self.assertEqual(sha256(script.read_bytes()).hexdigest(), values["EXPORT_SHA256"])
                        self.assertIn(values["SOURCE_RUN"], script.read_text())
                        self.assertIn("subprocess.run([sys.executable, '-B', '-u', str(script)], check=True)", call)
                        found.add(task)
                        continue
                    if task in ("Q12", "T43", "T44", "T46"):
                        expected_parent = "T44" if task == "T46" else "T40"
                        self.assertEqual(values["PARENT_TASK"], expected_parent)
                        self.assertEqual(recipes.SOURCES[task], (expected_parent,))
                        setup = "".join(cells[3]["source"])
                        self.assertIn("snapshot_download(BASE, revision=REVISION", setup)
                        if task == "Q12":
                            self.assertIn('run(PROJECT, BASE_DIR, OUTPUT, DEVICE, "holdout")', call)
                        elif task == "T46":
                            self.assertIn('if coverage["passed"]:', call)
                            self.assertEqual(values["CHANGE"], "split-subtract")
                            for phase in ("train", "evaluate"):
                                self.assertIn(f'DEVICE, "{phase}", replay=CHANGE, matched_run=SOURCE_RUN)', call)
                            self.assertEqual((settings.steps, settings.lr, settings.save_every), (36, 5e-6, 12))
                        elif task == "T44":
                            self.assertIn(values["REPLAY"], ("focused", "uniform"))
                            for phase in ("train", "evaluate"):
                                self.assertIn(f'DEVICE, "{phase}", replay=REPLAY)', call)
                            self.assertEqual((settings.steps, settings.lr, settings.save_every), (36, 5e-6, 12))
                        else:
                            self.assertIn('main(PROJECT, BASE_DIR, DRIVE, RUN_NAME, CONTROL_DIR, DEVICE, "train")', call)
                            self.assertIn('main(PROJECT, BASE_DIR, DRIVE, RUN_NAME, CONTROL_DIR, DEVICE, "evaluate")', call)
                            self.assertEqual((settings.steps, settings.lr, settings.save_every), (36, 5e-6, 12))
                        found.add(task)
                        continue
                    self.assertIn("run_task(GROUP, TASK, kit, expected_parent=PARENT_TASK", call)
                    if task.startswith("T"):
                        if task not in ("Q12", "T43", "T44", "T46", "T48", "T49", "T50", "T51", "T52", "T53"):
                            self.assertIn("change=CHANGE, parameters=PARAMETERS", call)
                    if task not in ORIGINAL_TASKS:
                        # Notebooks for the research main line run the current helpers; older ones stay pinned.
                        setup = "".join(cells[3]["source"])
                        pinned = ast.literal_eval(re.search(r"TOOL_HASHES = (\{.*?\})", setup, re.S).group(1))
                        revision = re.search(r'TOOLS_REVISION = "([a-f0-9]{40})"', setup)[1]
                        # The claimed research notebooks retain the verified helpers used by their owner.
                        if revision == "5f2e113e1ccb3217d283174b3f2320b13962b740":
                            expected_hashes = {
                                "group_model.py": "0d1be8166b4d934dc6739bb574f8fca94df14531eca8cf37e2bdddc7af5796b5",
                                "group_recipes.py": "f1f4580a63046d3fa13c315fec179c575c44eef4d59d9d1c158086ed301cfb73",
                                "group_workflow.py": "cb59c82f4202623e0e8b9f218c1a3739f31080be3116bbcb7085b414181fefee",
                            }
                        elif revision == "103adc68d1c10fc601ce0786f082924ba1fedd46":
                            expected_hashes = {
                                "group_model.py": "b7005c3952fc799c437a818576cb61b4e6279282b0b52491946f0e6d2a2b2766",
                                "group_recipes.py": "d29cdd1a8b6e11690837d848ab7b4efe1eacf645c6379b5b784996432d12a181",
                                "group_workflow.py": "36bb857cbdc5e1ac4bb6c06355364cabd03145b219abdc7b3115b893e242cbfa",
                            }
                        elif revision == "e919776da8fd6ec3704b55a7df58ee13e0ee7494":
                            expected_hashes = {
                                "group_model.py": "c4b4a766bda1a309a709dad3e7496fdc9ca628be593f6d97a724b7ffb85f1cf2",
                                "group_recipes.py": "cd1e88da68bd99f60c1d61dd9925b7a2fd2a65794d647dee0f6216a4898a848a",
                                "group_workflow.py": "fe58cd3e8c07458a20bfd592c58aee2bef4c881b810d85cde216830c04b2618f"
                            }
                        elif revision == "15b017cbc38c0427fb12016b438ff705f19f288d":
                            expected_hashes = {
                                "group_model.py": "c4b4a766bda1a309a709dad3e7496fdc9ca628be593f6d97a724b7ffb85f1cf2",
                                "group_recipes.py": "983e09d09a7834a63a2ae8b490686a10baf0b28cbd0f246876bcc0852889a5e9",
                                "group_workflow.py": "0e602ea7be4538fbc7b499b0d5c5d3f8a75fc4d143cf5a8daa929fe1c7e9ed22"
                            }
                        elif revision == "98eccc102d7bbbe4f12c6773eb1f1de499a7ba11":
                            expected_hashes = {
                                "group_model.py": "14a6c947183034d2e0b95efeb1d5a0b405b208b591a915bc43f1ad50872a61bf",
                                "group_recipes.py": "06e6b98ff257d78815ec995a44c55ffeffaee0ca969091d4779785ee3e2c06e8",
                                "group_workflow.py": "7637d9ecf38416e2633c730d78e8401cc1a1ac7b929b5285a5507154bd22153c"
                            }
                        elif revision == "6ca34074f9060ebf6f75073e88596e722007202d":
                            expected_hashes = {
                                "group_model.py": "44255111669fc00d70e248a98f1d5888f593056f137aa5efec528e5062e51725",
                                "group_recipes.py": "158e268c9eb57c060337874342b71efa3aac9e559048fc5c8f7d971ce5647591",
                                "group_workflow.py": "f114994d87486a139723d11a6a7a073e304d1375603b045bde3a6d4c08af7997",
                            }
                        elif revision == "ad19c09e68361efe748eb9970cff4f146feb29aa":
                            expected_hashes = {'group_model.py': 'ea04f88efd52aa11c191a2175d74b4955de1f214265d3990b1b017496845d53e', 'group_recipes.py': 'e90459d3bd0865ce9faebfce2eb6a5f0055557eb91c404498c214b17a486b443', 'group_workflow.py': '0ce7920572d74a53e1448e20cb4f10f8e86e2a879c48d1f20766353416caa5db'}
                        elif revision == "c731b1cce773d0c754d549117c3728b13dc1b43f":
                            expected_hashes = {'group_model.py': 'af181a8381d77ab66f2cfa4e8b934cd563260cbf97e28a4ab44a912087e351ad', 'group_recipes.py': '0e6de8e0afd14f8698707b5279c1d7762b80d646fc6e9044e7253107e2104f19', 'group_workflow.py': '0219c198200337be16d1ef9e3175140ec4ec9e86f2a86bff7c3898cd31218c72'}
                        elif revision == "8991cf1f5d1e047e59d825dedf4c27bc256860ab":
                            expected_hashes = {
                                "group_model.py": "c8213cb387bad372c022716cca2659d06f542dd7975afa9750b5d76b5bbc0f45",
                                "group_recipes.py": "1e78effbcff6a312aa3defa3c105c28ff0d4c85da9752fbcbd9c246f375da1e8",
                                "group_workflow.py": "5ee18c4e085c48e7241e3314aa627baff1d813471e47e012a9ed7d28fc7912d7"
                            }
                        elif revision == "8ef97a7a077f5a26db412cd5fad852390291f96b":
                            expected_hashes = {
                                "group_model.py": "4ea8f84ce311b3576e21b2d904c7ac42b35d4511b052be69993a614fe867b050",
                                "group_recipes.py": "50344ffb1689f6a179d2824aebfd261a3ae3634328f158820683ff992e3bcec0",
                                "group_workflow.py": "1ad7623f1163c7045110500c4f1f10cf21f54e702f08d277aa92f2b304dd9d6b"
                            }
                        elif revision == "af954577fdf39e3739689f2db7e381f84ee10fe4":
                            expected_hashes = {"group_model.py": "fd2352fcd751059227c224e4948ad35b15f0b44d1f73b69642d80c8141a76fb8",
                                               "group_recipes.py": "009a48cd1e3857d8b453af225d251604709120018a15fcc9e5f5713d5dd76610",
                                               "group_workflow.py": "a4960c146f3bbc5ffd27ad2893879d727fddeff4e731d1920043d2dc39e2e4be"}
                        elif revision == "7f59b7b81aa344af6cf3f391ef096cdbb897ddca":
                            expected_hashes = {
                                "group_model.py": "bdaaf7834b8f9771fb01e0d38c16dcb9cc79c8af8706b11dd24c719276f69239",
                                "group_recipes.py": "65b95bee93c869cd68b17bba478fc50c21a35833d70987c245088c14d6836d5d",
                                "group_workflow.py": "3859a92eacb66c0375db7433625e5129ff4e9097af8542751cfe656a236575e7",
                                "partial_product_traces.py": "aeb0857081d025588c5def9e048672ec5aac7647f4f1ff9f39a5084b4a13767e"
}
                        elif revision == "437625a7dd4be69f0048c18ccd6b1f72c341844e":
                            expected_hashes = {'group_model.py': '658f8e788c7c8f48b660513a03d3e8bac0c6def47020da4282fa909083ba981a', 'group_recipes.py': '90b3ca40d149a603231927328d4897a434bb75f1a4c5995788372714280a3beb', 'group_workflow.py': '2ad4f71c76ba027143e27dfd22eb01f178f1ecc14b83153668827b132ef37869', 'partial_product_traces.py': '3f00bd229048e6d2baeb254833e2c9a69b6bc0c12467fffc14ec20650ababb3e'}
                        elif task == "T47":
                            expected_hashes = {'group_model.py': '1c977f3ab9ec1c4407bd8cebfb6192069e4464d572e99e5d00144bc275f56f41', 'group_recipes.py': '7755f3afa2c887ddcf9e2bde93f02d6eb2b59a19e9b672324bcc42122a70e7ab', 'group_workflow.py': '52b175ffe0ccbb62ded4b5717d78a7508415dbb0a8cfe6b62befd3424147f6d1', 'clean_trace_filter.py': '7fad36aea24f31cbce156fab7ab720389ed1499ae6bc1c29430d904ad54f5561'}
                        elif task == "T54":
                            expected_hashes = {"group_model.py": "7745e53ecc343bd2411c43cd265927c9603588500a79a9023aed31a521abf2b3",
                                               "group_recipes.py": "cc05d07d0786816ed36c19788df3eb337168dbc212efe3e580638260f0e80670",
                                               "group_workflow.py": "e6e9b31f14b95d4358b3fd2997519c44ca725a413b0d6c984cd49ee78c3e4e5f"}
                        elif task == "T55":
                            self.assertEqual(revision, "9c12591935f7ea969873387586a53cab0556bdc6")
                            expected_hashes = {
                                "clean_trace_filter.py": "7fad36aea24f31cbce156fab7ab720389ed1499ae6bc1c29430d904ad54f5561",
                                "fine_steps.py": "73e0ef356775963724a241f6a7a06f1f5d653f541a0839da6e0c802a412985b9",
                                "group_model.py": "7745e53ecc343bd2411c43cd265927c9603588500a79a9023aed31a521abf2b3",
                                "group_recipes.py": "07f789d6e2bd5343ed185eb6054e1f4a5b0db8a257e99ff13f7d4770ac06d83b",
                                "group_workflow.py": "4570c4037da5ab976d2aade78088d620497850de9ff27f647c12f24aecbbeb8c",
                            }
                        elif task == "T65":
                            self.assertEqual(revision, T65_REVISION)
                            expected_hashes = {
                                "clean_trace_filter.py": "e5377c7424c1ae14f68f8089ba7ca8a710dc2a4a1afaf8f8eb6a4fa992ef50f8",
                                "fill_in_subtraction.py": "b32a89688a9444c29e32a4bac69142630e02959df50fb7c0cc46157703f5cbc2",
                                "group_model.py": "b611be1a074320b9b352f71ff72b4a50c1a23662e2f3fdf8b2b7656066a35255",
                                "group_recipes.py": "912e1349b1b0c527850421c307eae1cb7b1e5db376ffc5fa991153941dc46632",
                                "group_workflow.py": "cddcb249ec8cb574f02c58c71cdc5e8f9fd325b5c8bc1812b940c5910c166c03",
                            }
                        elif task in ("T131", "T132", "T133"):
                            # T131 was pinned again at node 9 (seed 44, Q32); T132 keeps its node-8 pin.
                            node9 = task != "T132"
                            self.assertEqual(revision, "bede0cbd61aa5d27eea8bddeacb7725b1c934c08" if node9
                                             else "c7b27c417163419c950c18035fec8195e52175e6")
                            controls = ["12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus"]
                            if task == "T133":
                                controls.append("12-11-23-57_C_sft-grpo-T131-fromT00-script-traces")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"],
                                              values["CONTROL_RUN_IDS"]),
                                             ("", "T00", recipes.DESCRIPTIONS[task], 42, controls))
                            run_cell = "".join(cells[6]["source"])
                            self.assertIn('if not any(name in gpu for name in ("A100", "L4")):', run_cell)
                            self.assertIn("Connect one NVIDIA A100 or L4 GPU", "".join(cells[2]["source"]))
                            self.assertIn('"script_traces", "reward"', "".join(cells[3]["source"]))
                            self.assertIn("sys.path.insert(0, str(kit))", "".join(cells[3]["source"]))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            self.assertIn("Final GRPO (step-0300)" if task == "T133" else "Final GRPO (step-0240)",
                                          "".join(cells[8]["source"]))
                            self.assertIn('run_task("F", "Q31", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            self.assertIn('"compared-to-sft.json"', "".join(cells[8]["source"]))
                            self.assertEqual(node9, 'run_task("F", "Q32", kit, expected_parent=TASK'
                                             in "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "e5e044b549649c147157cc3b68eca2cddfa6093e8c96b40b4e2942b780456e14",
                                "group_recipes.py": "3a775e28e7bc8bf95f8e92928097e015b2684c841bb65ba6946a496bcfc50755",
                                "group_workflow.py": "6126ae9157695530311a0667348636766b86f15026303043c4eddbec3c8fa176",
                                "script_traces.py": "46ea41f372f1af0845ec00334de81dc7f9726e3a22dd011d9d85fa173daef70c",
                            } if node9 else {
                                "group_model.py": "3aa50ed5a32b7b79b647406c85fb3173c74efd3c7b5a7968b55cfc273cf2cb76",
                                "group_recipes.py": "c9c8e8673eeb61279624c8fcadcd4138ab643541ac7e57d63b011a6ee73caddd",
                                "group_workflow.py": "cd2b93f26d795f76d9fb94e585257e2d20b61471ed59de5192cf3fcfd4cc1cd1",
                                "script_traces.py": "46ea41f372f1af0845ec00334de81dc7f9726e3a22dd011d9d85fa173daef70c",
                            }
                        elif task == "T130":
                            self.assertEqual(revision, "c0b1241975605fe9d6cfc0a837c8d6d57439ad5e")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"],
                                              values["CONTROL_RUN_IDS"]),
                                             ("", "T121", "clean-root", 42, ["12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus"]))
                            run_cell = "".join(cells[6]["source"])
                            self.assertIn("if not any(name in gpu for name in CLEAN_ROOT_GPUS):", run_cell)
                            self.assertIn("done = completed_run(drive_results(), TASK, SOURCE_RUN, CHANGE, SEED)", run_cell)
                            self.assertIn("Connect one NVIDIA A100 or L4 GPU", "".join(cells[2]["source"]))
                            self.assertIn('"clean_lineage", "clean_trace_filter"', "".join(cells[3]["source"]))
                            self.assertIn("CHAIN = clean_root_chain(kit)\nSOURCE_RUN = CHAIN[\"T121\"]", run_cell)
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            self.assertIn("for run in CHAIN.values()", "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_lineage.py": "82b967bc2a1eccba6e4b2449fb05c5ad0dce1f85bb6b63c1d1c6c7128e1fdee5",
                                "clean_trace_filter.py": "5d24e43c9a5c8d56e5173c8cffd1e21a4ec127f5da8c203350586d6080c71424",
                                "fill_in.py": "01fefa28ad5cb5bed5313d4f861c40b8bd7073b0b3534b29da309d441e96688b",
                                "fill_in_partials.py": "a473bc9cf8a4b3dafa783a7586a14e5fad74b61e9f4b8fc7ec02a8ff5a4b0ae5",
                                "group_model.py": "3aa50ed5a32b7b79b647406c85fb3173c74efd3c7b5a7968b55cfc273cf2cb76",
                                "group_recipes.py": "717126620f7d21a765c6db810692411b2fa06232c3ea1af10c27f391120d4ce2",
                                "group_workflow.py": "94afa4902b82073cfbb3296e85911f3e995602a794ebb060e9edaa11310702c9",
                            }
                        elif task == "T129":
                            self.assertEqual(revision, "3d80d6fa5d56cdf402aed12ece7e5c915bb86bb3")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-09-03-23_C_sft-grpo-T121-fromT115-recollected", "T121", "subtract-focus", 42))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "3aa50ed5a32b7b79b647406c85fb3173c74efd3c7b5a7968b55cfc273cf2cb76",
                                "group_recipes.py": "e192e98fc22c302773ff51383906763636e64dc4126745bccb3e0edb418c0b0c",
                                "group_workflow.py": "1efde76a43149e5ac5c25bef09bc35014aa637f0874e66b0357ccf6d6a4cb295",
                            }
                        elif task == "T128":
                            self.assertEqual(revision, "ae3b768e7a126b8b7e526da1dd4f1ecc43d7943b")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-07-23-36_C_sft-grpo-T116-fromT61-seed43", "T116", "focused-correctness", 42))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "49fea83b7054f664e46114268ee8851b069642bfd870a6f1563978ad7b8d2627",
                                "group_recipes.py": "a1938a669f8744ad91a50e7f2b41917195c9749e26ed30c970a6e9b4e1339e86",
                                "group_workflow.py": "dd5f893487eeac16686e583f10ab9aeaf96c1671d72c9b420f776a32d6d0610b",
                            }
                        elif task == "T127":
                            self.assertEqual(revision, "2c0c6d57aca3d4ecaa5b8d6b678aa428bd8d04e4")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-09-10-08_C_sft-grpo-T124-fromT121-unscaled-correctness", "T124", "focused-correctness", 42))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "49fea83b7054f664e46114268ee8851b069642bfd870a6f1563978ad7b8d2627",
                                "group_recipes.py": "6a042901a992e3f0f7c8479e07f4bf28e1e0fc1161bb715dd110f52f57b7cffe",
                                "group_workflow.py": "dd5f893487eeac16686e583f10ab9aeaf96c1671d72c9b420f776a32d6d0610b",
                            }
                        elif task == "T126":
                            self.assertEqual(revision, "ced77616acfd03e62a3318358221d3012528528f")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-09-12-02_C_sft-grpo-T123-fromT120-merged-complement", "T123", "unscaled-correctness", 42))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "49fea83b7054f664e46114268ee8851b069642bfd870a6f1563978ad7b8d2627",
                                "group_recipes.py": "7a25f6ab650f8dec8a5c90a099aabbaf9270fe5284e7de402e7c5a88fc4e9ac5",
                                "group_workflow.py": "dd5f893487eeac16686e583f10ab9aeaf96c1671d72c9b420f776a32d6d0610b",
                            }
                        elif task in ("T135", "T136", "T137"):
                            self.assertEqual(revision, "ab2dd675830482bc6a0bd81fd7f62b301444b820")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"],
                                              values["CONTROL_RUN_IDS"], values["SCREEN"], values["SCREEN_TASKS"],
                                              values["SCREEN_SEEDS"]),
                                             ("", "T00", recipes.DESCRIPTIONS[task], 42,
                                              ["12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus",
                                               "12-12-01-56_C_sft-grpo-T131-fromT00-traces-seed43"],
                                              task == "T135", ["T135", "T136", "T137"], [42, 43, 44]))
                            self.assertIn("sft_only=True", call)
                            self.assertIn('if not any(name in gpu for name in ("A100", "L4")):', call)
                            self.assertIn('run_task("F", "Q32", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            self.assertIn("node11_screen_release.tar.gz", "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "30c0618c36edcfdb06ef06b51dd8f3c54d1ec556001a6a11aebadec887197439",
                                "group_recipes.py": "c75ecc8ca9bf6d7eadf0271e7e01001e1075a0193fdd1d955c0b9a1a8db94dbb",
                                "group_workflow.py": "6437f5d27a59ecc444d7eba67025946115cbaf92879a8beaae5709e63d4ab5b0",
                                "script_traces.py": "18a54daa1026d304f4c5ceb79f72e8b7dd5480e2db1779bd372d3e9e9a672b8e",
                            }
                        elif task == "Q34":
                            self.assertEqual(revision, "ab2dd675830482bc6a0bd81fd7f62b301444b820")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"],
                                              values["OTHER_SOURCE_RUNS"]),
                                             ("12-11-23-57_C_sft-grpo-T131-fromT00-script-traces", "T131",
                                              "checkpoint-average",
                                              ["12-12-01-56_C_sft-grpo-T131-fromT00-traces-seed43",
                                               "12-12-06-13_C_sft-grpo-T133-fromT00-stable-grpo",
                                               "12-12-08-44_C_sft-grpo-T133-fromT00-stable-seed43"]))
                            expected_hashes = {
                                "group_model.py": "30c0618c36edcfdb06ef06b51dd8f3c54d1ec556001a6a11aebadec887197439",
                                "group_recipes.py": "c75ecc8ca9bf6d7eadf0271e7e01001e1075a0193fdd1d955c0b9a1a8db94dbb",
                                "group_workflow.py": "6437f5d27a59ecc444d7eba67025946115cbaf92879a8beaae5709e63d4ab5b0",
                            }
                        elif task == "T134":
                            self.assertEqual(revision, "22adb0cb476e42122845d9234b8c24db4bbe8fac")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"],
                                              values["CONTROL_RUN_IDS"]),
                                             ("", "T00", "carry-free", 42,
                                              ["12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus",
                                               "12-11-23-57_C_sft-grpo-T131-fromT00-script-traces",
                                               "12-12-06-13_C_sft-grpo-T133-fromT00-stable-grpo"]))
                            self.assertIn('if not any(name in gpu for name in ("A100", "L4")):', call)
                            self.assertIn("Final GRPO (step-0300)", "".join(cells[8]["source"]))
                            self.assertIn('run_task("F", "Q32", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "e5e044b549649c147157cc3b68eca2cddfa6093e8c96b40b4e2942b780456e14",
                                "group_recipes.py": "e6a018ae21f440c9c51577b7006155671b689dd7070e5b850e2185a7d7e45ad0",
                                "group_workflow.py": "2006161a4b69f4a442c1e80dcbd0d317f1eca064632ccfd48f5cc24602bf1e5e",
                                "script_traces.py": "12c10b0b0bf6295fdd9a973fce643f1cef4c968a2f0563a171c6e1f48cd80c00",
                            }
                        elif task == "Q32":
                            self.assertEqual(revision, "bede0cbd61aa5d27eea8bddeacb7725b1c934c08")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"],
                                              values["OTHER_SOURCE_RUNS"]),
                                             ("12-11-23-57_C_sft-grpo-T131-fromT00-script-traces", "T131",
                                              "sampled-validation",
                                              ["12-12-01-56_C_sft-grpo-T131-fromT00-traces-seed43",
                                               "12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus"]))
                            self.assertIn('if not any(name in gpu for name in ("A100", "L4")):', call)
                            expected_hashes = {
                                "group_model.py": "e5e044b549649c147157cc3b68eca2cddfa6093e8c96b40b4e2942b780456e14",
                                "group_recipes.py": "3a775e28e7bc8bf95f8e92928097e015b2684c841bb65ba6946a496bcfc50755",
                                "group_workflow.py": "6126ae9157695530311a0667348636766b86f15026303043c4eddbec3c8fa176",
                            }
                        elif task == "Q31":
                            self.assertEqual(revision, "dbb7973f64232fa0d5ea8620f8db1b3250506d15")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"]),
                                             ("12-09-12-02_C_sft-grpo-T123-fromT120-merged-complement", "T123", "dtype-check"))
                            self.assertEqual(len(values["OTHER_SOURCE_RUNS"]), 3)
                            expected_hashes = {
                                "group_model.py": "49fea83b7054f664e46114268ee8851b069642bfd870a6f1563978ad7b8d2627",
                                "group_recipes.py": "c1697b65e9713e2c393ff4f5161d0a4edf9cb5f8fa797aa2c33477861052ed24",
                                "group_workflow.py": "dd5f893487eeac16686e583f10ab9aeaf96c1671d72c9b420f776a32d6d0610b",
                            }
                        elif task == "T125":
                            self.assertEqual(revision, "d93fe52f9984fe9797349af02556649e3b67afa8")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-09-03-23_C_sft-grpo-T121-fromT115-recollected", "T121", "borrow-routed", 42))
                            self.assertIn('("fill_in_borrow_routed", "fill_in_routed", "fill_in_partials", "fill_in_complement", "fill_in",', "".join(cells[3]["source"]))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_trace_filter.py": "0be11f89ab6b1b227bc15c805772f066e3b7e998b6a1cd400c17de07f9c5ed32",
                                "fill_in.py": "a20feca01cebf1a092aac4e1915e02027e1038223df7ad13e945abf849498f6a",
                                "fill_in_complement.py": "0979e0ca444c047a91148614e7293d4dc2322a41c6ea2e79c0e3a2a74ef251f9",
                                "fill_in_partials.py": "a473bc9cf8a4b3dafa783a7586a14e5fad74b61e9f4b8fc7ec02a8ff5a4b0ae5",
                                "fill_in_routed.py": "5f9c4306f9ceb1379c23ddaf5abe067e190a324822b9f57d9baded1dab7e235a",
                                "fill_in_borrow_routed.py": "7189fc0081444b298906c8d8d84399a95c4bae300affa8873a9f44de74fc08ff",
                                "group_model.py": "49fea83b7054f664e46114268ee8851b069642bfd870a6f1563978ad7b8d2627",
                                "group_recipes.py": "eb343ee5ed8b5b143f0e5e8dcf73980378b2ea701caafa28ca15e072bc47ef6a",
                                "group_workflow.py": "0dc9b52d0a9188d9e26cc6b2e693ded9c03d56a5f58e93c432d0a7a090bce522",
                            }
                        elif task == "T124":
                            # First run at 2fdfafc stopped at the worker's start check; re-pinned to fb5ecc6.
                            self.assertEqual(revision, "fb5ecc6d4e6ddac49df5368442a5994ea2822709")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-09-03-23_C_sft-grpo-T121-fromT115-recollected", "T121", "unscaled-correctness", 42))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "49fea83b7054f664e46114268ee8851b069642bfd870a6f1563978ad7b8d2627",
                                "group_recipes.py": "f5e8de5f276af95fda1b40837951863a72e6fabe1315cd1a6db11ce6b5c1474a",
                                "group_workflow.py": "b4a2c543024385ae29ebc5e25fd14523460bedae8918470d00b88b40c5fc08f1",
                            }
                        elif task in ("T122", "T123"):
                            self.assertEqual(revision, "125398fd8458f070435ae3e8eaba61d081f43686")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             {"T122": ("12-09-03-23_C_sft-grpo-T121-fromT115-recollected", "T121", "hundreds-routed", 42),
                                              "T123": ("12-09-00-52_C_sft-grpo-T120-fromT116-self-collected", "T120", "merged-complement", 42)}[task])
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_trace_filter.py": "0be11f89ab6b1b227bc15c805772f066e3b7e998b6a1cd400c17de07f9c5ed32",
                                "fill_in.py": "a20feca01cebf1a092aac4e1915e02027e1038223df7ad13e945abf849498f6a",
                                "fill_in_complement.py": "0979e0ca444c047a91148614e7293d4dc2322a41c6ea2e79c0e3a2a74ef251f9",
                                "fill_in_partials.py": "a473bc9cf8a4b3dafa783a7586a14e5fad74b61e9f4b8fc7ec02a8ff5a4b0ae5",
                                "fill_in_routed.py": "5f9c4306f9ceb1379c23ddaf5abe067e190a324822b9f57d9baded1dab7e235a",
                                "fill_in_complement_merged.py": "56280c994606f1b9c6024f531c0598fd8b3ad495f0935a55ca1abb5e407a6e14",
                                "group_model.py": "dc0199e176025afd0f84797d0528a7e8a775d3ffb27e9b6a6bc48712ce5f9275",
                                "group_recipes.py": "ae0495fd7d018674c059f0d3cb5caba2ad2012af5b3a64b478d732c98ff304ae",
                                "group_workflow.py": "58c3f5afe92a0e03b1ff037defc63b1639b4a9315f5c3ada7aa218fb9726ae3d",
                            }
                            if task == "T122":
                                del expected_hashes["fill_in_complement_merged.py"]
                        elif task == "T121":
                            self.assertEqual(revision, "1a15f9ef96d6a9f225a498a57369883fe12a96e3")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-07-22-30_E_training-curriculum-T115-fromT61-seed43", "T115", "recollected", 42))
                            self.assertIn('("fill_in_partials", "fill_in",', "".join(cells[3]["source"]))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_trace_filter.py": "0be11f89ab6b1b227bc15c805772f066e3b7e998b6a1cd400c17de07f9c5ed32",
                                "fill_in.py": "cd7008e09c00013e1a0a221ffb42dbd2987c329b3277779d526962328ec0a332",
                                "fill_in_partials.py": "39b7ff54565202246f8d7bb230a086e6304083b1788c14e852272ad33258bf35",
                                "group_model.py": "dc0199e176025afd0f84797d0528a7e8a775d3ffb27e9b6a6bc48712ce5f9275",
                                "group_recipes.py": "f4a099f5a6864d82ee9151df21dd5a5056e5ccf9d90a0489ed32d063a1a70cbf",
                                "group_workflow.py": "58c3f5afe92a0e03b1ff037defc63b1639b4a9315f5c3ada7aa218fb9726ae3d",
                            }
                        elif task == "T120":
                            self.assertEqual(revision, "baa419be0f4a76f6bc4829cf4c79a20323e2efda")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"], values["SEED"]),
                                             ("12-07-23-36_C_sft-grpo-T116-fromT61-seed43", "T116", "self-collected", 42))
                            self.assertIn('"fill_in_complement_self", "fill_in_complement", "fill_in"', "".join(cells[3]["source"]))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_trace_filter.py": "0be11f89ab6b1b227bc15c805772f066e3b7e998b6a1cd400c17de07f9c5ed32",
                                "fill_in.py": "e831b8bef8f35b929ae62efb4d089899fa8b55e56af63c5b4bd432804d2f8fcc",
                                "fill_in_complement.py": "0979e0ca444c047a91148614e7293d4dc2322a41c6ea2e79c0e3a2a74ef251f9",
                                "fill_in_complement_self.py": "c0055204a326c3261486993980094a70bdbf1a244a2183ddfa29ab43f4352caa",
                                "group_model.py": "dc0199e176025afd0f84797d0528a7e8a775d3ffb27e9b6a6bc48712ce5f9275",
                                "group_recipes.py": "6e4aaa9d812f1fde52b308e098d55f95197eb4748507d84af2ec7ce4c8750ff9",
                                "group_workflow.py": "58c3f5afe92a0e03b1ff037defc63b1639b4a9315f5c3ada7aa218fb9726ae3d",
                            }
                        elif task == "T119":
                            self.assertEqual(revision, "ac01a9f93972b868fc56d4b55343edf1fe7bbf53")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"]),
                                             ("12-07-23-36_C_sft-grpo-T116-fromT61-seed43", "T116", "replay-distance"))
                            expected_hashes = {'group_model.py': 'dc0199e176025afd0f84797d0528a7e8a775d3ffb27e9b6a6bc48712ce5f9275', 'group_recipes.py': '4b11aaaeb2501ee8f172f0e0dc7905bae119581f72f9f896c7c044d0a80d5940', 'group_workflow.py': '58c3f5afe92a0e03b1ff037defc63b1639b4a9315f5c3ada7aa218fb9726ae3d'}
                        elif task == "Q30":
                            self.assertEqual(revision, "021e90fd7a1ffbea506b4eccd27869a7ecf44cb4")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"]),
                                             ("12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage", "T61", "verify-probe"))
                            expected_hashes = {
                                "clean_trace_filter.py": "0be11f89ab6b1b227bc15c805772f066e3b7e998b6a1cd400c17de07f9c5ed32",
                                "fill_in.py": "3d3016268b13a25673145c152c018048f275dd3b73e1bc5642a37accadda26d7",
                                "group_model.py": "dc0199e176025afd0f84797d0528a7e8a775d3ffb27e9b6a6bc48712ce5f9275",
                                "group_recipes.py": "49cd946466896de239749f75eb85eb0c6b8fd752bcb14a2ac1a18cbf8ebee83e",
                                "group_workflow.py": "58c3f5afe92a0e03b1ff037defc63b1639b4a9315f5c3ada7aa218fb9726ae3d",
                                "verify_probe.py": "3b8ba5fb8e1b3b03dc187c8c3d882178b29b15bed9df432e94d1850f22b93800",
                            }
                        elif task == "Q29":
                            self.assertEqual(revision, "e93da015f59d8912150c264a3b62f37cbeba28b9")
                            self.assertEqual((values["SOURCE_RUN"], values["PARENT_TASK"], values["CHANGE"]),
                                             ("12-07-22-30_E_training-curriculum-T115-fromT61-seed43", "T115",
                                              "repetition-penalty"))
                            expected_hashes = {
                                "group_model.py": "dc0199e176025afd0f84797d0528a7e8a775d3ffb27e9b6a6bc48712ce5f9275",
                                "group_recipes.py": "fb13906c95aab365ad4afce2ae7d869583a5e7c608db8fd4186ded1527745b34",
                                "group_workflow.py": "03e2c74bf285ad71210d685f71c20892da095d40a3d93db929938cff0ff6780d",
                            }
                        elif task in ("T118", "Q28"):
                            # Q28 ran at 6fab769; T118 ran at 606d15f and was re-pinned when fresh-LoRA tasks gained the
                            # GRPO temperature and learning-rate overrides.
                            self.assertEqual(revision, {"Q28": "6fab7691243ea0ea74952916d09b9b30960adc06",
                                                        "T118": "5e94d3d5ea8dd951441a97521ce7779f876bd5c6"}[task])
                            self.assertEqual((values["SOURCE_RUN"], values["SEED"]),
                                             ("12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage", 42))
                            if task == "T118":
                                self.assertEqual((values["CHANGE"], values["PARAMETERS"]), ("fixed-chunks", {}))
                                self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_trace_filter.py": "0be11f89ab6b1b227bc15c805772f066e3b7e998b6a1cd400c17de07f9c5ed32",
                                "fill_in.py": "3d3016268b13a25673145c152c018048f275dd3b73e1bc5642a37accadda26d7",
                                "fill_in_chunks.py": "dde341867df00a889634e5b17c6ef60164996f1b108d37cf56455d88c30900b1",
                                "fill_in_fixed_chunks.py": "61257d336406bff06d9425601fc99a1e3d63bc9d6891c9fbcbad30c9d40c5ccd",
                                "group_model.py": "5b021ada9a02b8d70317997e955693e7f7fb6f901f4787eab5be479c94f55747",
                                "group_recipes.py": "a48718d0ab24ea14f21fe2d80ccca17adb2eaa1d60356ccbabe1e3bfca376c64",
                                "group_workflow.py": "5538b45709dc19ead1377759eedea3a919ec111b80e38f2f1f3fdbffb9c49771",
                            }
                            if task == "T118":
                                expected_hashes.update({
                                    "fill_in_chunks.py": "bac6b70d2d4fc415ee3ba5624e9ec28af6694dd8f7bae050be6e2eb5d6639dd3",
                                    "group_recipes.py": "5da392f5f8c9b1c605900dcab116fd765cf0d27618a5469348b73652ab887ef3",
                                    "group_workflow.py": "4538ece25c42f384a6fb64547a536236643b87ed15efff549952a1d5f40c61e5",
                                })
                            self.assertIn('"fill_in_fixed_chunks", "fill_in_chunks", "fill_in"', "".join(cells[3]["source"]))
                        elif task in ("T117", "Q27"):
                            # Q27 ran at 23aca74; T117 was re-pinned when fresh-LoRA tasks gained the SFT epoch override.
                            self.assertEqual(revision, {"Q27": "23aca74300263adadde9d92a34081292fdb253f3",
                                                        "T117": "69a3cad71b0574f16e7c23b61cbe32f22708dc82"}[task])
                            self.assertEqual((values["SOURCE_RUN"], values["SEED"]),
                                             ("12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage", 42))
                            if task == "T117":
                                self.assertEqual(values["CHANGE"], "digit-chunks")
                                self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_trace_filter.py": "0be11f89ab6b1b227bc15c805772f066e3b7e998b6a1cd400c17de07f9c5ed32",
                                "fill_in.py": "3d3016268b13a25673145c152c018048f275dd3b73e1bc5642a37accadda26d7",
                                "fill_in_chunks.py": "fc14c0fc2bde60472b8da5b1fcf6edda686b7b8e6a7e134d07cf10a12f74c536",
                                "group_model.py": "1b814dac1a57ed8c5361b41d3a70ba9d602a459edc25535d0f4df36830b565c2",
                                "group_recipes.py": "e436b0dc8031eb91260815ed40d4a4fc19c643d16c8edb717adff35ee25d13c8",
                                "group_workflow.py": "adea02fbe11ebbb341db9803ebc4df52b83910e3cb94bdb6652b4724b061b8e9",
                            }
                            if task == "T117":
                                expected_hashes.update({
                                    "group_model.py": "5b021ada9a02b8d70317997e955693e7f7fb6f901f4787eab5be479c94f55747",
                                    "group_recipes.py": "ff486ea47c9a0c716571131fee7cd3219047ccdbe12fafa181cfadb8b0d255d2",
                                    "group_workflow.py": "daedffb24f99c4b30d8eec9f4a1e63942c73e49fb9465cef0ec3705a8e6f3e55",
                                })
                        elif task in ("T116", "Q26"):
                            self.assertEqual(revision, "419568170bfe28a9f1407fb9045b9cf0b6b6eeb0")
                            self.assertEqual((values["SOURCE_RUN"], values["SEED"]),
                                             ("12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage", 42))
                            if task == "T116":
                                self.assertEqual(values["CHANGE"], "hundred-complement")
                                self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "clean_trace_filter.py": "e5377c7424c1ae14f68f8089ba7ca8a710dc2a4a1afaf8f8eb6a4fa992ef50f8",
                                "fill_in.py": "e6b280cd8d6adbda7c80f8116b84f940d311f618dfdea434876a023e37b69229",
                                "fill_in_complement.py": "38b9d3b6c3d1516ca3b91f1c204523b96af5dfced9406cfeb3f466441ff2f2eb",
                                "group_model.py": "1b814dac1a57ed8c5361b41d3a70ba9d602a459edc25535d0f4df36830b565c2",
                                "group_recipes.py": "ec4416dc33ecfb25bc412fda8d9fb148177f44cca36c66ec017a22f6f73e50b1",
                                "group_workflow.py": "e524c9fbd3d3b37f73ff7fa9f8b79e565232a66212f91bdf46c3622eb617b75d",
                            }
                        elif task == "T115":
                            self.assertEqual(revision, "23a48896205951b55e902df8385204ec8d7442bf")
                            self.assertEqual((values["SOURCE_RUN"], values["SEED"], values["CHANGE"]),
                                             ("12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage", 42, "focused-replay"))
                            self.assertIn('run_task("F", "Q25", kit, expected_parent=TASK', "".join(cells[8]["source"]))
                            expected_hashes = {
                                "group_model.py": "1b814dac1a57ed8c5361b41d3a70ba9d602a459edc25535d0f4df36830b565c2",
                                "group_recipes.py": "719600e6ad05864cd1c797e53dfd49b0d1bbd90da68925848003c3cc8fab4c51",
                                "group_workflow.py": "1dae62fdc04a1b387a2ab2db0c91947793351fbda03dee5012aeda1c27bca38b",
                            }
                        elif task == "Q25":
                            self.assertEqual(revision, T65_REVISION)
                            self.assertEqual((values["SOURCE_RUN"], values["CHANGE"]),
                                             ("12-06-06-08_C_sft-grpo-T65-fromT61-split-subtraction", "greedy-train"))
                            expected_hashes = {
                                "group_model.py": "b611be1a074320b9b352f71ff72b4a50c1a23662e2f3fdf8b2b7656066a35255",
                                "group_recipes.py": "912e1349b1b0c527850421c307eae1cb7b1e5db376ffc5fa991153941dc46632",
                                "group_workflow.py": "cddcb249ec8cb574f02c58c71cdc5e8f9fd325b5c8bc1812b940c5910c166c03",
                            }
                        elif task == "T61":
                            self.assertEqual(revision, "0df3f80fa8951cb62279a7ea8ab62ef092f4eff4")
                            expected_hashes = {
                                "clean_lineage.py": "5eded668d26b0f717f781b453f26ecb4d171dbbfc58d2f40c8c65db76bb639bc",
                                "clean_trace_filter.py": "e5377c7424c1ae14f68f8089ba7ca8a710dc2a4a1afaf8f8eb6a4fa992ef50f8",
                                "group_model.py": "b611be1a074320b9b352f71ff72b4a50c1a23662e2f3fdf8b2b7656066a35255",
                                "group_recipes.py": "498debdedf8167fc9372bdc125a1517001de326dfaff20371b375a7037517df4",
                                "group_workflow.py": "1b98c01d58d034e7862b253672bea83a67ad4f1b11b24e89edbdf4241faf78aa",
                            }
                        elif task == "T60":
                            self.assertEqual(revision, "aacf394e0be8288029d36f17c0868cfdb9b0c1c4")
                            expected_hashes = {
                                "clean_lineage.py": "5eded668d26b0f717f781b453f26ecb4d171dbbfc58d2f40c8c65db76bb639bc",
                                "clean_trace_filter.py": "e5377c7424c1ae14f68f8089ba7ca8a710dc2a4a1afaf8f8eb6a4fa992ef50f8",
                                "group_model.py": "b611be1a074320b9b352f71ff72b4a50c1a23662e2f3fdf8b2b7656066a35255",
                                "group_recipes.py": "a1f5a3e8cf7ce951c3696942398ee75e11979a46639beeac0f232e98e2bb5b6e",
                                "group_workflow.py": "8c094eed2a0ee832e2cf12fc9a81e336107744f9cbf3b2b130aa6b8b3e7f7146",
                            }
                        else:
                            expected_hashes = {name: sha256((ARCHIVE / "tools" / name).read_bytes()).hexdigest()
                                               for name in ("group_model.py", "group_recipes.py", "group_workflow.py", "partial_product_traces.py")}
                        self.assertEqual(pinned, expected_hashes)
                    found.add(task)
        discovered = set(ARCHIVE.glob("*.ipynb")) | set((ARCHIVE / "outdate").glob("*/*.ipynb"))
        self.assertSetEqual(listed, discovered)
        self.assertCountEqual(training_ids, [*recipes.CHANGES, "T03"])
        self.assertEqual(found, expected)
        self.assertEqual(found, recipes.DESCRIPTIONS.keys())
        self.assertEqual(len(found), 171)
        for task, description in ORIGINAL_DESCRIPTIONS.items():
            self.assertEqual(recipes.DESCRIPTIONS[task], description)
        for name in recipes.GROUP_NAMES.values():
            self.assertRegex(name, r"[A-Z]_[a-z0-9]+(?:-[a-z0-9]+)*")
        for description in recipes.DESCRIPTIONS.values():
            self.assertRegex(description, r"[a-z0-9]+(?:-[a-z0-9]+)*")

    def test_run_name_allocation(self):
        # The same notebook stem and change share the atomic same-minute collision counter.
        instant = datetime(2026, 10, 30, 12, 40, tzinfo=timezone.utc)
        with TemporaryDirectory() as temp:
            def issue(_):
                return recipes.allocate_run(Path(temp), "B_lora-allocation", "T04", "T01",
                                            "r4-a8", instant, notebook_feature="qkvo").name
            with ThreadPoolExecutor(max_workers=4) as pool:
                actual = set(pool.map(issue, range(4)))
        first = "10-30-08-40_B_lora-allocation-T04-fromT01-qkvo-r4-a8"
        self.assertEqual(actual, {first, first+"-r2", first+"-r3", first+"-r4"})

    def test_optional_feature_and_change_limits(self):
        with TemporaryDirectory() as temp:
            configs = Path(temp)
            base = "C_sft-grpo-T03-fromT00"
            for feature in ("", "warm", "warm-start", "warm-start-sft"):
                for change in ("", "grpo150", "grpo150-seed42"):
                    folder = recipes.allocate_run(configs, "C_sft-grpo", "T03", "T00", change,
                                                  notebook_feature=feature)
                    suffix = "-".join(part for part in (base, feature, change) if part)
                    self.assertEqual(folder.name.split("_", 1)[1], suffix)
            before = set(configs.iterdir())
            for feature, change in (("a-b-c-d", ""), ("", "a-b-c"), ("a--b", ""), ("", "../bad")):
                with self.assertRaises(ValueError):
                    recipes.allocate_run(configs, "C_sft-grpo", "T03", "T00", change, notebook_feature=feature)
            self.assertEqual(set(configs.iterdir()), before)

    def test_original_recipes_unchanged(self):
        for task, change in ORIGINAL_CHANGES.items():
            self.assertEqual(asdict(recipes.recipe(task)), {**ORIGINAL_BASE, **change}, task)
        for task in ORIGINAL_TASKS:
            if task not in ("Q01", "Q02"):
                parent = {"T00": "T00", "Q00": "Q00", "T04": "T01", "T11": "T02"}.get(task, "T00")
                self.assertEqual(recipes.preceding_task(task), parent)
            expected = {"T00": ("Q00",), "T04": ("T00", "T01"), "T11": ("T02",)}.get(
                task, ("T00",) if task.startswith("T") else ())
            self.assertEqual(recipes.controls_for(task), expected)
        for task in ("Q01", "Q02"):
            with self.assertRaises(ValueError):
                recipes.preceding_task(task)
        # Notebook variants: numeric fields plus a fixed prompt template; nothing beyond the course limits.
        self.assertEqual(recipes.recipe("T21", {"lr": 1e-4, "prompt": "worked_example"}).prompt, "worked_example")
        for task, bad in (("T00", {"prompt": "per_difficulty"}), ("T27", {"greedy_tokens": 200}),
                          ("T21", {"training_tokens": 160}), ("T21", {"targets": "all"}), ("T20", {"steps": 2.5})):
            with self.assertRaises(ValueError):
                recipes.recipe(task, bad)

    def test_trainable_counts(self):
        # Rank-1 LoRA widths (input + output) from Qwen2.5-0.5B: hidden 896, MLP 4864, 2 of 14 heads for K/V.
        hidden, mlp, kv = 896, 4864, 896 * 2 // 14
        self.assertEqual(recipes.LORA_WIDTHS, {"q_proj": 2 * hidden, "k_proj": hidden + kv, "v_proj": hidden + kv,
                                               "o_proj": 2 * hidden, "gate_proj": hidden + mlp,
                                               "up_proj": hidden + mlp, "down_proj": mlp + hidden})
        expected = {"T00": 540_672, "T01": 270_336, "T04": 540_672, "T05": 540_672, "T23": 549_888,
                    "T24": 270_336, "T27": 540_672, "T33": 964_608, "T34": 964_608, "T38": 964_608, "T45": 964_608,
                    "T47": 964_608, "T54": 964_608, "T115": 964_608,
                    **{t: 549_888 for t in ("T20", "T21", "T22", "T25", "T26", "T37", "T40")}}
        for task, count in expected.items():
            self.assertEqual(recipes.recipe(task).trainable_count, count, task)
        self.assertEqual(recipes.recipe("T21", {"mlp_rank": 2}).trainable_count, 964_608)
        for bad_task, bad_params in (("T00", {"mlp_rank": 2}), ("T33", {"mlp_rank": 3}),
                                     ("T34", {"save_every": 25})):
            with self.assertRaises(ValueError):
                recipes.recipe(bad_task, bad_params)
        for task in recipes.CHANGES:
            self.assertLessEqual(recipes.recipe(task).trainable_count, 1_000_000)
        # Rank changes at fixed alpha keep T00's alpha x LR update size (rank 8, alpha 16, LR 2e-5).
        base = recipes.recipe("T00")
        for task in ("T23", "T24"):
            settings = recipes.recipe(task)
            self.assertAlmostEqual(settings.alpha * settings.lr, base.alpha * base.lr)
        self.assertEqual((recipes.recipe("T23").lr, recipes.recipe("T24").lr), (1e-5, 2e-5))

    @unittest.skipUnless(importlib.util.find_spec("trl"), "needs the pinned TRL")
    def test_trl_batch_rules(self):
        from trl import GRPOConfig

        with TemporaryDirectory() as temp:
            for task in recipes.CHANGES:
                s = recipes.recipe(task)
                config = GRPOConfig(output_dir=temp, per_device_train_batch_size=s.microbatch, max_steps=s.steps,
                                    gradient_accumulation_steps=s.accumulation, num_generations=s.group_size,
                                    max_prompt_length=s.max_prompt_length, max_completion_length=s.training_tokens,
                                    loss_type=s.loss_type, epsilon_high=s.epsilon_high, beta=s.beta,
                                    scale_rewards=s.scale_rewards, mask_truncated_completions=s.mask_truncated,
                                    report_to="none", bf16=False, fp16=False, use_vllm=False)
                self.assertEqual(config.generation_batch_size, s.microbatch * s.accumulation, task)
                self.assertEqual(config.generation_batch_size % s.group_size, 0, task)
        main = recipes.recipe("T21")
        self.assertEqual((main.prompts_per_step, main.group_size, main.training_tokens, main.greedy_tokens),
                         (8, 8, 128, 128))
        self.assertEqual(recipes.fit_to_pool(main, 1500).steps, 2 * 187)
        self.assertEqual(recipes.fit_to_pool(recipes.recipe("T21", {"passes": 3}), 1500).steps, 3 * 187)
        self.assertEqual(recipes.fit_to_pool(recipes.recipe("T20", {"steps": 40}), 1500).steps, 40)
        # T22 runs T21's update count, split into 25% warm-up and 75% focused stages.
        self.assertEqual(recipes.stage_steps(recipes.recipe("T22"), 1500), [93, 281])
        self.assertEqual(recipes.stage_steps(recipes.recipe("T22", {"passes": 1}), 1499), [46, 141])
        self.assertEqual(sum(recipes.stage_steps(recipes.recipe("T22", {"passes": 3}), 1500)),
                         recipes.fit_to_pool(recipes.recipe("T21", {"passes": 3}), 1500).steps)
        # T34 trains on all 1,798 rows (minus 2 prompt examples): 224 updates/pass x 2 = 448 -> [112, 336].
        self.assertEqual(recipes.stage_steps(recipes.recipe("T34"), 1798), [112, 336])
        # Verify group_model rejects non-positive --stage-steps before loading any model.
        import group_model as gm
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("checkpoints", "logs", "configs"):
                (root / sub).mkdir()
            with patch.object(gm, "drive_results", lambda: root):
                for bad_steps in ("0", "-1"):
                    argv = ["group_model.py", "grpo", "--kit", str(KIT), "--task", "T34",
                            "--output", str(root / "checkpoints" / "out"), "--logs", str(root / "logs" / "out"),
                            "--stage-steps", bad_steps]
                    with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                        with self.assertRaises(SystemExit):
                            gm.main()

    @unittest.skipUnless(importlib.util.find_spec("trl"), "needs the pinned TRL")
    def test_sampler_length(self):
        from trl.trainer.grpo_trainer import RepeatSampler

        for pool in (1500, 1499, 685, 64):
            options = dict(data_source=range(pool), mini_repeat_count=8, batch_size=8, repeat_count=4, seed=42)
            sampler = full_chunk_sampler(**options)
            self.assertEqual(len(list(sampler)), len(sampler))
            # transformers 4.52.4: updates per pass = ceil(ceil(len(sampler) / 64) / accumulation 4).
            planned = -(-(-(-len(sampler) // 64)) // 4)
            self.assertEqual(planned, pool // 8)
            self.assertEqual(list(full_chunk_sampler(**options)), list(RepeatSampler(**options)))
        # TRL's own length counts the dropped partial set of prompts, which is what full_chunk_sampler corrects.
        original = RepeatSampler(data_source=range(685), mini_repeat_count=8, batch_size=8, repeat_count=4)
        self.assertGreater(len(original), len(list(original)))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_masked_kl(self):
        import torch

        policy = torch.tensor([[-1.0, -2.0, -1000.0], [-0.5, -60000.0, -60000.0]], dtype=torch.float16)
        reference = torch.tensor([[-1.5, -1.0, 0.0], [-0.5, 0.0, 0.0]], dtype=torch.float16)
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        delta = torch.tensor([-0.5, 1.0, 0.0])
        self.assertAlmostEqual(masked_kl(policy, reference, mask), (delta.exp() - delta - 1).mean().item(), places=6)
        self.assertIsNone(masked_kl(policy, reference, torch.zeros_like(mask)))
        extreme = masked_kl(policy, reference, torch.ones_like(mask))
        self.assertTrue(torch.isfinite(torch.tensor(extreme)))

    def test_continued_sft_arms_share_replay_and_match_budget(self):
        answers = {r["id"]: int(r["answer"]) + 1 for r in TRAIN}
        focused = recipes.continuation_examples(TRAIN, answers, "mistakes", 42)
        uniform = recipes.continuation_examples(TRAIN, answers, "uniform", 42)
        self.assertEqual(focused["shared_uniform"], uniform["shared_uniform"])
        for arm in (focused, uniform):
            self.assertEqual(len(set(arm["shared_uniform"] + arm["arm_specific"])), 480)
        shapes = {r["id"]: recipes.template_of(r["expression"]) for r in TRAIN}
        self.assertEqual(Counter(shapes[i] for i in focused["arm_specific"]),
                         dict.fromkeys(recipes.TEMPLATES[3:], 80))
        with self.assertRaises(ValueError):
            recipes.continuation_examples(TRAIN, {r["id"]: int(r["answer"]) for r in TRAIN}, "mistakes", 42)

    def test_second_half_counts_new_questions_once_and_includes_threshold(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            patterns = {"both": {0, 8}, "first": {7}, "second": {8, 9, 15}, "neither": set()}
            items = [{"id": key, "sample": index, "correct": index in hits}
                     for key, hits in patterns.items() for index in range(16)]
            (folder / "completions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in reversed(items)))
            self.assertEqual(workflow.compare_draws(folder, 1),
                             {"questions": 4, "first_8": 2, "second_8": 2, "all_16": 3,
                              "new_questions": 1, "threshold": 1, "run_g16": True})
            self.assertFalse(workflow.compare_draws(folder, 2)["run_g16"])

    def test_sampling_and_rewards(self):
        rows = TRAIN
        for task, counts in (("T11", (450,300,150)), ("T12", (75,75,150))):
            settings = recipes.recipe(task)
            tracker = recipes.TrainingGroups(training_rows(rows, settings), settings, 42)
            order = tracker.order
            self.assertEqual(len(set(order)), len(order))
            first = Counter(tracker.by_id[i]["difficulty"] for i in order[:sum(counts)])
            self.assertEqual(tuple(first[k] for k in ("easy","medium","hard")), counts)
            if task == "T11":
                last = Counter(tracker.by_id[i]["difficulty"] for i in order[900:])
                self.assertEqual(tuple(last[k] for k in ("easy","medium","hard")), (150,300,450))
            self.assertEqual(tracker.next_inputs(0)[0]["train_id"], order[0])
        for task, expected in (("T00", (1,.1,0,.1)), ("T06", (1,0,0,0)), ("T07", (1,.05,-.1,0))):
            settings = recipes.recipe(task)
            tracker = recipes.TrainingGroups(training_rows(rows, settings), settings, 42)
            key = rows[0]["id"]
            gold = int(rows[0]["answer"])
            result = tracker.score([f"FINAL: {gold}",f"FINAL: {gold+1}","missing",f"FINAL: {gold+1}"],
                                   [[0]*n for n in (48,56,64,64)], [gold]*4, [key]*4)
            for a,b in zip(result, expected, strict=True):
                self.assertAlmostEqual(a,b)
        settings = recipes.recipe("T13")
        tracker = recipes.TrainingGroups(training_rows(rows, settings), settings, 42)
        inputs = tracker.next_inputs(0)
        self.assertFalse(tracker.latest_pool_draw)
        row = inputs[0]
        key, gold = row["train_id"], row["answer"]
        tracker.score([f"FINAL: {gold}","invalid","invalid","invalid"], [[0]]*4, [gold]*4, [key]*4)
        self.assertEqual(tracker.next_inputs(1)[4]["train_id"], key)
        self.assertTrue(tracker.latest_pool_draw)
        tracker.score(["invalid"]*4, [[0]]*4, [gold]*4, [key]*4)
        self.assertNotIn(key, tracker.mixed)
        starter = recipes.prompt_for(rows[0]["expression"],"starter")
        alternate = recipes.prompt_for(rows[0]["expression"],"without_example")
        self.assertEqual(alternate[0]["content"]+" For example: FINAL: 42", starter[0]["content"])

    def test_soft_length_penalty(self):
        for length, penalty in ((0, 0), (96, 0), (104, 0.025), (112, 0.05), (128, 0.1), (200, 0.1)):
            self.assertAlmostEqual(recipes.soft_length_penalty(length), penalty)
        settings = recipes.recipe("T26")
        self.assertEqual((settings.reward, settings.training_tokens, settings.mask_truncated), ("soft_length", 128, False))
        tracker = recipes.TrainingGroups(training_rows(TRAIN, settings), settings, 42)
        key, gold = TRAIN[0]["id"], int(TRAIN[0]["answer"])
        texts = [f"FINAL: {gold}"] * 3 + [f"FINAL: {gold + 1}"] * 3 + ["truncated working", "no final line"]
        lengths = [96, 112, 128, 90, 112, 128, 128, 120]
        expected = [1, 0.95, 0.9, 0.1, 0.05, 0, 0, 0]
        result = tracker.score(texts, [[0] * n for n in lengths], [gold] * 8, [key] * 8)
        for actual, value in zip(result, expected, strict=True):
            self.assertAlmostEqual(actual, value)
        self.assertTrue(all(value >= 0 for value in result))
        self.assertEqual(tracker.summary()["mixed_reward_fraction"], 1.0)


class ResearchPolicies(unittest.TestCase):
    def test_holdout(self):
        held = recipes.holdout_ids(TRAIN)
        shuffled = TRAIN[:]
        random.Random(7).shuffle(shuffled)
        self.assertEqual(held, recipes.holdout_ids(shuffled))
        self.assertEqual(len(set(held)), 300)
        self.assertEqual(len(held), 300)
        by_id = {row["id"]: row for row in TRAIN}
        self.assertEqual(Counter(recipes.template_of(by_id[k]["expression"]) for k in held),
                         {t: 50 for t in recipes.TEMPLATES})
        self.assertEqual(Counter(by_id[k]["difficulty"] for k in held), {"easy": 100, "medium": 100, "hard": 100})
        rows = workflow.split_rows(KIT, "holdout")
        self.assertEqual([row["id"] for row in rows], held)
        outside = [row["id"] for row in TRAIN if row["id"] not in set(held)]
        self.assertEqual(len(outside), 1500)
        self.assertFalse(set(outside) & set(held))
        for split in ("validation", "test"):
            self.assertEqual(Counter(recipes.template_of(r["expression"]) for r in workflow.split_rows(KIT, split)),
                             {t: 300 // 6 if split == "validation" else 100 for t in recipes.TEMPLATES})

    def test_prompt_templates(self):
        self.assertEqual(recipes.prompt_for("12 + 3", "starter"), messages("12 + 3"))
        example = recipes.WORKED_EXAMPLE
        row = next(r for r in TRAIN if r["id"] == example["id"])
        self.assertEqual((row["expression"], int(row["answer"])), (example["expression"], example["answer"]))
        lines = example["text"].splitlines()
        self.assertEqual(lines[0], f"Example: {row['expression']}")
        self.assertEqual(parse_answer("\n".join(lines[1:])), int(row["answer"]))
        self.assertEqual(lines[1:], ["33 * 50 = 1650", "1650 - 83 = 1567", "FINAL: 1567"])
        # The examples' answers sit in worked_example / split_examples prompts, so their questions must stay out of
        # the holdout that chooses templates and checkpoints, and out of validation and test.
        self.assertNotIn(example["id"], recipes.holdout_ids(TRAIN))
        for sid in recipes.SPLIT_EXAMPLES["ids"]:
            srow = next(r for r in TRAIN if r["id"] == sid)
            self.assertNotIn(sid, recipes.holdout_ids(TRAIN))
            self.assertIn(srow["expression"], recipes.SPLIT_EXAMPLES["text"])
            self.assertIn(f"FINAL: {int(srow['answer'])}", recipes.SPLIT_EXAMPLES["text"])
            for split in ("validation", "test"):
                self.assertNotIn(srow["expression"], {r["expression"] for r in workflow.split_rows(KIT, split)})
        self.assertEqual(len(recipes.training_pool(TRAIN, "split_examples")), 1498)
        self.assertEqual(len(recipes.training_pool(TRAIN, "split_examples", include_holdout=True)), 1798)
        for split in ("validation", "test"):
            self.assertNotIn(example["expression"], {r["expression"] for r in workflow.split_rows(KIT, split)})
        for template in recipes.PROMPT_TEMPLATES:
            # Each prompt is one fixed text with the expression substituted: no ID, difficulty or label.
            fixed = json.dumps(recipes.prompt_for("<expression>", template))
            self.assertNotRegex(fixed.lower(), r"easy|medium|hard|difficult|train_|validation_|test_")
            self.assertIn("FINAL:", fixed)
            for item in TRAIN + VALIDATION:
                prompt = recipes.prompt_for(item["expression"], template)
                self.assertEqual(json.dumps(prompt), fixed.replace("<expression>", item["expression"]))
            self.assertEqual([m["role"] for m in json.loads(fixed)],
                             ["system", "user"] if template == "system_prompt" else ["user"])
        with self.assertRaises(ValueError):
            recipes.prompt_for("1 + 2", "per_difficulty")

    def test_failure_classification(self):
        gold = VALIDATION[:6]
        answers = [int(r["answer"]) for r in gold]
        traces = [
            {"completion": f"FINAL: {answers[0]}", "prediction": answers[0], "finished": True, "tokens": 6},
            {"completion": f"FINAL: {answers[1] + 1}", "prediction": answers[1] + 1, "finished": True, "tokens": 6},
            {"completion": "**FINAL:** 5", "prediction": INVALID, "finished": True, "tokens": 9},
            {"completion": "Step 1: 2 * 3 = 6\nStep", "prediction": INVALID, "finished": False, "tokens": 128},
            {"completion": f"FINAL: {answers[4] + 2}", "prediction": answers[4] + 2, "finished": False, "tokens": 128},
            {"completion": f"FINAL: {answers[5]}\nextra", "prediction": INVALID, "finished": True, "tokens": 8},
        ]
        for row, trace in zip(gold, traces):
            trace["id"] = row["id"]
            self.assertEqual(parse_answer(trace["completion"]), trace["prediction"])
        table, outcomes = workflow.classify_failures(gold, traces, INVALID)
        self.assertEqual([o["outcome"] for o in outcomes], ["correct", "wrong_answer", "rejected_final_line",
                                                            "truncated", "wrong_answer", "rejected_final_line"])
        self.assertEqual({k: table["all"][k] for k in ("rows", "correct", *workflow.FAILURES)},
                         {"rows": 6, "correct": 1, "truncated": 1, "rejected_final_line": 2, "wrong_answer": 2})
        for template in recipes.TEMPLATES:
            mine = [o for o in outcomes if o["template"] == template]
            self.assertEqual(table[template]["rows"], len(mine))
        self.assertEqual(completion_length([5, 6, 151645, 151643, 151643], {151645, 151643}), (3, True))
        self.assertEqual(completion_length([5, 6, 7], {151645}), (3, False))

    def test_t39_keeps_both_original_run_ids(self):
        root = ARCHIVE.parent / "result"
        for name in workflow.LEGACY_T39_RUN_IDS:
            original = json.loads((root / "configs" / name / "run.json").read_bytes())
            current = workflow.source_run(root, name)
            self.assertEqual((original["task"], current["task"], current["original_task"]), ("T38", "T39", "T38"))
            self.assertEqual(current["run_id"], original["run_id"])
            self.assertEqual(current["from_task"], "T36")
        self.assertIn("T38", recipes.GROUPS["G"])
        self.assertIn("T39", recipes.GROUPS["C"])

    def test_targeted_and_uniform_t36_training_traces(self):
        source = ARCHIVE.parent / "result/logs/12-04-07-52_D_grpo-reward-sampling-T36-fromT21-provided-label/grpo/groups.jsonl"
        arms = {}
        expected_hard = {"uniform": 67, "targeted": 160}
        held = set(recipes.holdout_ids(TRAIN))
        for arm, count in expected_hard.items():
            rows, audit = workflow.trace_sft_examples(TRAIN, source, arm, 42)
            arms[arm] = {r["id"]: r["completion"] for r in rows}
            self.assertEqual(len(rows), 480)
            self.assertEqual(len(arms[arm]), len(rows))
            self.assertTrue(held.isdisjoint(arms[arm]))
            self.assertEqual(audit["by_shape"]["DD * DD - DD"], count)
        shared = arms["uniform"].keys() & arms["targeted"].keys()
        self.assertEqual(len(shared), 387)
        self.assertTrue(all(arms["uniform"][i] == arms["targeted"][i] for i in shared))
        # A correct final number can conceal two compensating arithmetic errors.
        for arm in arms.values():
            self.assertNotIn("68 * 73 = 4954\n4954 - 66 = 4898\nFINAL: 4898", arm.values())

    def test_rft_filtering(self):
        held = set(recipes.holdout_ids(TRAIN))
        inside = [r for r in TRAIN if r["id"] in held][:1]
        one_op = [r for r in TRAIN if r["id"] not in held and recipes.template_of(r["expression"]) in recipes.TEMPLATES[:3]][:2]
        multi_op = [r for r in TRAIN if r["id"] not in held and recipes.template_of(r["expression"]) == "DD * DD - DD"][:1]
        rows = {r["id"]: r for r in TRAIN}
        a, b = one_op
        m = multi_op[0]
        right = lambda r, extra="": f"{extra}FINAL: {int(r['answer'])}"
        wrong = lambda r: f"FINAL: {int(r['answer']) + 1}"
        samples = [
            {"id": a["id"], "completion": right(a, "long working\n"), "tokens": 30, "finished": True},
            {"id": a["id"], "completion": right(a, "x\n"), "tokens": 20, "finished": True},
            {"id": a["id"], "completion": right(a, "x\n"), "tokens": 20, "finished": True},  # Duplicate text.
            {"id": a["id"], "completion": right(a, "yy\n"), "tokens": 25, "finished": True},
            {"id": a["id"], "completion": right(a), "tokens": 5, "finished": False},  # Hit the token limit.
            {"id": a["id"], "completion": right(a, "z\n"), "tokens": 129, "finished": True},
            {"id": a["id"], "completion": wrong(a), "tokens": 3, "finished": True},
            {"id": a["id"], "completion": right(a) + "\nextra", "tokens": 4, "finished": True},
            {"id": b["id"], "completion": wrong(b), "tokens": 6, "finished": True, "correct": True},
            # Multi-op: prefer explicit arithmetic equation lines over meaningless `===` or a shorter unsplit guess.
            {"id": m["id"], "completion": right(m), "tokens": 7, "finished": True},
            {"id": m["id"], "completion": right(m, "=====\n"), "tokens": 12, "finished": True},
            {"id": m["id"], "completion": right(m, "76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n"), "tokens": 42, "finished": True},
            {"id": m["id"], "completion": right(m, "76 * 92 = 6992\n"), "tokens": 18, "finished": True},
            {"id": inside[0]["id"], "completion": right(inside[0]), "tokens": 5, "finished": True},
        ]
        examples, table = recipes.rft_examples(TRAIN, samples, held, parse_answer, INVALID)
        expected = [
            (a["id"], 20, right(a, "x\n")),
            (a["id"], 25, right(a, "yy\n")),
            (m["id"], 42, right(m, "76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n")),
            (m["id"], 18, right(m, "76 * 92 = 6992\n")),
        ]
        expected.sort(key=lambda t: (t[0], -recipes.working_equations(t[2]) if t[0] == m["id"] else t[1], t[1], t[2]))
        self.assertEqual([(e["id"], e["tokens"], e["completion"]) for e in examples], expected)
        for item in examples:
            self.assertNotIn(item["id"], held)
            self.assertEqual(parse_answer(item["completion"]), int(rows[item["id"]]["answer"]))
            self.assertEqual(item["expression"], rows[item["id"]]["expression"])
        self.assertEqual(sum(t["questions"] for t in table.values()), 1500)
        self.assertEqual(sum(t["with_example"] for t in table.values()), 2)
        self.assertEqual(sum(t["examples"] for t in table.values()), 4)
        # Template-balanced RFT (T37) caps every template to the smallest non-empty template count deterministically.
        extra_one_op = [r for r in one_op if r["id"] not in (a["id"], b["id"])][:3]
        imbalanced = list(samples) + [
            {"id": r["id"], "completion": right(r, "a + b = c\n"), "tokens": 12, "finished": True}
            for r in extra_one_op
        ]
        bal1, btab1 = recipes.rft_examples(TRAIN, imbalanced, held, parse_answer, INVALID,
                                           balance_templates=True, seed=42)
        bal2, _ = recipes.rft_examples(TRAIN, imbalanced, held, parse_answer, INVALID,
                                       balance_templates=True, seed=42)
        self.assertEqual(bal1, bal2)
        nonempty_counts = [v["examples"] for v in btab1.values() if v["examples"] > 0]
        self.assertEqual(set(nonempty_counts), {min(nonempty_counts)})
        self.assertEqual(sum(v["examples"] for v in btab1.values()), len(bal1))
        with self.assertRaises(ValueError):
            recipes.rft_examples(TRAIN, [{"id": "validation_0000", "completion": "", "tokens": 1, "finished": True}],
                                 held, parse_answer, INVALID)

    def test_difficulty_pool(self):
        counts = {f"s{i:03d}": (8, 8) for i in range(60)}
        counts.update({f"h{i:03d}": (6, 8) for i in range(40)})  # 0.75 >= easy_threshold -> mastered
        counts.update({f"m{i:03d}": (i % 5 + 1, 8) for i in range(50)})  # 1/8..5/8 < 0.75 -> mixed
        counts.update({f"f{i:03d}": (0, 8) for i in range(40)})  # 0/8 -> kept 100% by default
        pool, sizes = recipes.difficulty_pool(counts, "42-stage1")
        self.assertEqual(sizes, {"questions": 190, "easy_threshold": 0.75, "mastered": 100, "mastered_kept": 12,
                                 "mixed": 50, "pass_rate_0": 40, "pass_rate_0_kept": 40, "pool": 102})
        self.assertEqual(len(set(pool)), 102)
        self.assertTrue({k for k in counts if k.startswith("m")} <= set(pool))
        self.assertTrue({k for k in counts if k.startswith("f")} <= set(pool))
        self.assertEqual(sum(k.startswith(("s", "h")) for k in pool), 12)
        self.assertEqual(pool, recipes.difficulty_pool(counts, "42-stage1")[0])
        self.assertNotEqual(pool, recipes.difficulty_pool(counts, "42-stage2")[0])
        with self.assertRaises(ValueError):
            recipes.difficulty_pool({"x": (0, 0)}, 1)

    def test_mcnemar(self):
        self.assertEqual(workflow.mcnemar_p_value(10, 2), 158 / 4096)
        self.assertEqual(workflow.mcnemar_p_value(2, 10), 158 / 4096)
        self.assertEqual(workflow.mcnemar_p_value(0, 5), 1 / 16)
        self.assertEqual(workflow.mcnemar_p_value(0, 0), 1.0)
        self.assertEqual(workflow.mcnemar_p_value(3, 3), 1.0)
        self.assertAlmostEqual(workflow.mcnemar_p_value(30, 12), 0.0079159, places=7)
        with TemporaryDirectory() as temp:
            paths = []
            for name, correct in (("a.csv", range(0, 20)), ("b.csv", range(8, 30))):
                path = Path(temp) / name
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["id", "answer"])
                    for i, row in enumerate(VALIDATION):
                        writer.writerow([row["id"], row["answer"] if i in correct else INVALID])
                paths.append(path)
            result = workflow.paired(KIT, *paths)
        self.assertEqual((result["corrected"], result["newly_missed"]), (10, 8))
        self.assertAlmostEqual(result["mcnemar_p_value"], workflow.mcnemar_p_value(10, 8))


class StageRouting(unittest.TestCase):
    """Use a simulated worker. It creates CSV/trace fixtures and records stage paths, never weights."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stages = []
        self.adapters = set()
        self.bf16 = True
        self.correct = lambda flags: False  # Which simulated greedy passes answer every row correctly.
        self.collection_gate = True  # Whether the simulated T55 collection reaches its coverage gate.
        for name, replacement in (("drive_results", lambda: self.root), ("execute", self.worker),
                                  ("checked_adapter", self.lookup), ("bf16_supported", lambda: self.bf16)):
            ctx = patch.object(workflow, name, replacement)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.held = set(recipes.holdout_ids(TRAIN))

    def known(self, target):
        return target in self.adapters or (target / "adapter_model.safetensors").is_file()

    def lookup(self, root, run, stage):
        target = root / "checkpoints" / run / stage
        if not self.known(target):
            raise FileNotFoundError(target)
        return target

    def save(self, folder):
        folder.mkdir(parents=True)
        (folder / "adapter_config.json").write_text("{}")
        (folder / "adapter_model.safetensors").write_bytes(b"simulated")
        self.adapters.add(folder)

    def worker(self, cmd, config, logs):
        cmd = list(map(str, cmd))
        stage = cmd[cmd.index("-u")+2]
        flags = dict(zip(cmd[cmd.index("--kit")::2], cmd[cmd.index("--kit") + 1::2]))
        output = Path(flags["--output"])
        adapter = Path(flags["--adapter"]) if "--adapter" in flags else None
        if adapter:
            self.assertTrue(self.known(adapter), adapter)
        for given in (flags.get("--pool"), flags.get("--sft-data")):
            if given:
                self.assertTrue(Path(given).is_relative_to(self.root / "configs"))
        self.stages.append((stage, output, adapter, cmd))
        if stage in ("sft", "grpo"):
            if stage == "grpo" and "--pool" in flags:
                pool = json.loads(Path(flags["--pool"]).read_text())
                if recipes.recipe(flags["--task"]).pool not in recipes.FULL_MAIN_POOLS:
                    self.assertFalse(self.held & set(pool))
                if flags.get("--prompt") == "worked_example":
                    self.assertNotIn(EXAMPLE, pool)
                self.assertEqual("--stage-steps" in flags, flags["--task"] in recipes.TWO_STAGE_TASKS)
                last = int(flags.get("--stage-steps",
                                     recipes.fit_to_pool(recipes.recipe(flags["--task"]), len(pool)).steps
                                     if recipes.recipe(flags["--task"]).pool in recipes.FULL_MAIN_POOLS else 50))
                if flags["--task"] == "T34":
                    self.save(output)
                else:
                    for step in (25, last):
                        self.save(output / f"step-{step:04d}")
                    (output / "tokenizer").mkdir()
                    (output / "tokenizer" / "tokenizer_config.json").write_text("{}")
                workflow.write_json(Path(flags["--logs"]) / "stats.json",
                                    {"steps": last, "prompt_groups": 400, "mixed_reward_groups": 100,
                                     "mixed_reward_fraction": 0.25, "groups_with_correct_answer": 300})
            else:
                if "--sft-data" in flags:
                    data = [json.loads(x) for x in Path(flags["--sft-data"]).read_text().splitlines()]
                    rows = {r["id"]: r for r in TRAIN}
                    self.assertTrue(data)
                    if recipes.recipe(flags["--task"]).pool not in recipes.FULL_MAIN_POOLS:
                        self.assertFalse(self.held & {x["id"] for x in data})
                    if flags.get("--prompt") == "worked_example":
                        self.assertNotIn(EXAMPLE, {x["id"] for x in data})
                    for item in data:
                        self.assertEqual(parse_answer(item["completion"]), int(rows[item["id"]]["answer"]))
                    self.assertLessEqual(max(Counter(x["id"] for x in data).values()), 2)
                self.save(output)
            return
        if stage == "collect" and any(part.endswith("clean_lineage.py") for part in cmd):
            # T60: a fixture partial product stands in for the T36 collection of the hard question Q11 never saw.
            import clean_lineage
            ids = json.loads(Path(flags["--ids"]).read_text())
            self.assertEqual(Path(flags["--adapter"]), clean_lineage.teacher(self.root))
            found = {key: T60_FIXTURES[key] for key in ids if self.collection_gate and key in T60_FIXTURES}
            workflow.write_json(output / clean_lineage.PARTIALS_FILE, found)
            workflow.write_json(output / "coverage.json", {"required": len(ids), "covered": len(found),
                                                           "gate_passed": len(found) == len(ids)})
            return
        fill_in_format = next((name for name in recipes.FORMAT_TASKS.values() if name.startswith("fill_in_")
                               and any(Path(str(part)).name == f"{name}.py" for part in cmd)), None)
        if stage == "probe":  # Q30: the check outcomes of the 300 hard questions, as the GPU probe reports them.
            output.mkdir(parents=True, exist_ok=True)
            workflow.write_json(output / "verify-probe.json", {"questions": 300, "right answer, check agrees": 290,
                                                               "wrong answer, check disagrees": 10})
            return
        if stage == "collect" and fill_in_format:
            # T65, T116, T117, T118 and their probes: no hard question is filled in; T61's other traces stand in for the GPU collection.
            import fill_in
            fmt = import_module(fill_in_format)
            parent = fill_in.load_parent(flags["--parent-corpus"])
            examples = fill_in.build_corpus(fmt, TRAIN, parent, {}, int(flags["--seed"]))
            output.mkdir(parents=True, exist_ok=True)
            (output / fill_in.CORPUS_FILE).write_text("".join(json.dumps(e) + "\n" for e in examples))
            workflow.write_json(output / "coverage.json", {**fill_in.coverage(TRAIN, examples),
                                                           "gate_passed": self.collection_gate})
            self.collected_with = fill_in_format
            return
        if stage == "collect":
            # T55: the T47 traces that already fit the finer shape stand in for the GPU collection.
            import fine_steps
            parent = fine_steps.load_parent(flags["--parent-corpus"])
            examples = fine_steps.build_corpus(TRAIN, parent, {}, int(flags["--seed"]))
            output.mkdir(parents=True, exist_ok=True)
            (output / fine_steps.CORPUS_FILE).write_text("".join(json.dumps(e) + "\n" for e in examples))
            workflow.write_json(output / "coverage.json", {**fine_steps.coverage(TRAIN, examples),
                                                           "gate_passed": self.collection_gate})
            return
        if stage == "sample":
            rows = workflow.split_rows(KIT, flags["--sample-split"]) if "--sample-split" in flags else TRAIN
            if "--pool" in flags:
                chosen = set(json.loads(Path(flags["--pool"]).read_text()))
                rows = [r for r in rows if r["id"] in chosen]
            samples = int(flags["--samples"])
            output.mkdir(parents=True, exist_ok=True)
            with (output / "completions.jsonl").open("w") as stream:
                for row in rows:
                    index, gold = int(row["id"].split("_")[1]), int(row["answer"])
                    for s in range(samples):
                        right = index % 3 == 0 or (index % 3 == 1 and s % 2 == 0)
                        text = f"Working {s}\nFINAL: {gold}" if right else f"FINAL: {gold + 1}"
                        stream.write(json.dumps({"id": row["id"], "sample": s, "completion": text,
                                                 "prediction": parse_answer(text), "correct": right,
                                                 "tokens": 10 + s, "finished": s != samples - 1}) + "\n")
            return
        rows = workflow.split_rows(KIT, flags["--split"])
        right = self.correct(flags)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w",newline="") as csv_out, output.with_suffix(".jsonl").open("w") as traces:
            writer = csv.DictWriter(csv_out, fieldnames=["id","answer"])
            writer.writeheader()
            for row in rows:
                answer = int(row["answer"]) if right and "answer" in row else 0
                writer.writerow({"id":row["id"], "answer":answer})
                traces.write(json.dumps({"id":row["id"],"completion":f"FINAL: {answer}","prediction":answer,
                                         "tokens": 5, "finished": True})+"\n")

    def task(self, group, task, **kwargs):
        self.stages.clear()
        with redirect_stdout(StringIO()):
            return workflow.run_task(group, task, KIT, **kwargs)

    @staticmethod
    def final_checkpoint(flags):
        name = Path(flags.get("--adapter", "")).name
        return name.startswith("step-") and name != "step-0025"

    def flags(self, index):
        cmd = self.stages[index][3]
        return cmd[cmd.index("--kit") + 2:]

    def test_t60_fresh_partials_collects_every_hard_question_without_q11(self):
        import clean_lineage
        result = ARCHIVE.parent / "result"
        t36 = clean_lineage.T36_RUN
        for folder in (f"configs/{t36}", f"logs/{t36}", f"checkpoints/{t36}"):  # Q11's archive is absent.
            (self.root / folder).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(result / folder, self.root / folder)
        self.correct = self.final_checkpoint
        self.collection_gate = True
        t60 = self.task("C", "T60", source_id=t36, change="fresh-partials")
        self.assertRegex(t60["run_id"], r"_C_sft-grpo-T60-fromT36-fresh-partials(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages][:3], ["collect", "sft", "predict"])
        collection = t60["collection"]
        self.assertEqual((collection["q11_archive_read"], collection["covered_by_t36_rollouts"],
                          len(collection["to_collect"])), (False, 0, 68))
        self.assertEqual(len(json.loads(Path(self.flags(0)[self.flags(0).index("--ids") + 1]).read_text())), 68)

    def test_t60_rebuilds_t40_then_t61_rebuilds_t47_from_it(self):
        import clean_lineage
        result = ARCHIVE.parent / "result"
        t36, q11 = clean_lineage.T36_RUN, clean_lineage.Q11_RUN
        for folder in (f"configs/{t36}", f"logs/{t36}", f"evaluations/train/{q11}", f"checkpoints/{t36}"):
            (self.root / folder).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(result / folder, self.root / folder)
        self.correct = self.final_checkpoint
        self.collection_gate = False  # As on Colab: T36 never wrote a partial product for train_0565.
        dropped = self.task("C", "T60", source_id=t36, change="clean-partials")
        self.assertEqual([s[0] for s in self.stages][:3], ["collect", "sft", "predict"])
        self.assertEqual((dropped["sft_corpus"]["examples"], dropped["sft_corpus"]["by_template"]["DD * DD - DD"],
                          dropped["sft_corpus"]["dropped_without_partial_product"]), (479, 67, ["train_0565"]))
        self.collection_gate = True
        t60 = self.task("C", "T60", source_id=t36, change="clean-partials")
        self.assertRegex(t60["run_id"], r"_C_sft-grpo-T60-fromT36-clean-partials(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages][:3], ["collect", "sft", "predict"])
        self.assertIsNone(self.stages[1][2])  # A fresh LoRA, as in T40.
        self.assertEqual((t60["collection"]["hard_questions"], t60["collection"]["q11_covered"],
                          t60["collection"]["to_collect"]), (68, 67, ["train_0565"]))
        self.assertEqual((t60["sft_corpus"]["examples"], t60["sft_corpus"]["by_template"]["DD * DD - DD"],
                          t60["sft_corpus"]["arithmetic_check"]), (480, 68, False))
        self.assertEqual(json.loads(json.dumps(t60["settings"])), json.loads((result / "configs/12-04-12-42_C_sft-grpo-T40-fromT39-partials/run.json")
                                                     .read_text())["settings"])
        corpus = [json.loads(line) for line in (self.root / "configs" / t60["run_id"] / "sft-examples.jsonl").read_text().splitlines()]
        t40 = {json.loads(line)["id"]: json.loads(line)["completion"] for line in
               (result / "configs/12-04-12-42_C_sft-grpo-T40-fromT39-partials/sft-examples.jsonl").read_text().splitlines()}
        self.assertEqual(sum(t40.get(e["id"]) == e["completion"] for e in corpus), 479)
        self.assertEqual(next(e["completion"] for e in corpus if e["id"] == "train_0565"), T60_FIXTURES["train_0565"])

        with self.assertRaisesRegex(ValueError, "T61 needs an exact source run ID"):
            self.task("C", "T61", change="clean-lineage")
        with self.assertRaisesRegex(ValueError, "T61 reads a saved T60 run, not T36"):
            self.task("C", "T61", source_id=t36, change="clean-lineage")
        # The simulated worker writes no rollout log, and the T35 holdout predictions are not on this Drive yet.
        with self.assertRaisesRegex(FileNotFoundError, "T61 needs these inputs"):
            self.task("C", "T61", source_id=t60["run_id"], change="clean-lineage")
        (self.root / "logs" / t60["run_id"] / "grpo" / "groups.jsonl").write_text("")
        for name in (clean_lineage.T35_REF_RUN, clean_lineage.T35_BIN_RUN):
            os.symlink(result / "evaluations/holdout" / name, self.root / "evaluations/holdout" / name)
        t61 = self.task("C", "T61", source_id=t60["run_id"], change="clean-lineage")
        self.assertRegex(t61["run_id"], r"_C_sft-grpo-T61-fromT60-clean-lineage(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["sample", "sft", "predict", "grpo", "predict"])
        self.assertEqual(self.stages[0][2], self.root / "checkpoints" / t60["run_id"] / "adapter")
        self.assertIsNone(self.stages[1][2])  # A fresh LoRA, as in T47, not T60's adapter.
        sample_flags = self.flags(0)
        self.assertEqual([sample_flags[sample_flags.index(k) + 1] for k in ("--samples", "--prompt", "--temperature")],
                         ["64", "one_step_per_line", "1.0"])
        # T60's 480 SFT examples plus 250 worked T35 holdout predictions; the simulated top-up draws all fail.
        self.assertEqual((t61["top_up"]["questions"], t61["top_up"]["added"]), (1070, 0))
        self.assertEqual(t61["sft_corpus"]["examples"], 730)
        self.assertTrue(all(source.startswith((t60["run_id"], clean_lineage.T35_REF_RUN, clean_lineage.T35_BIN_RUN))
                            for source in t61["sft_corpus"]["by_source"]))
        self.assertEqual(json.loads(json.dumps(t61["settings"])), json.loads((result / "configs/12-04-23-25_C_sft-grpo-T47-fromT45-clean-full1800/run.json")
                                                     .read_text())["settings"])

    def test_t55_collects_with_t47_then_follows_its_recipe(self):
        self.correct = self.final_checkpoint
        parent = self.task("C", "T47")
        adapter = self.root / "checkpoints" / parent["run_id"] / "adapter"
        self.collection_gate = False
        with self.assertRaisesRegex(RuntimeError, "collection gate"):
            self.task("C", "T55", source_id=parent["run_id"], change="fine-steps")
        self.assertEqual([s[0] for s in self.stages], ["collect"])
        self.collection_gate = True
        with self.assertRaisesRegex(RuntimeError, "below the pre-registered 285"):
            self.task("C", "T55", source_id=parent["run_id"], change="fine-steps")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict"])
        self.correct = lambda flags: True
        record = self.task("C", "T55", source_id=parent["run_id"], control_ids=[parent["run_id"]], change="fine-steps")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T55-fromT47-fine-steps(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict", "grpo", "predict"])
        self.assertEqual(self.stages[0][2], adapter)
        corpus = Path(self.flags(0)[self.flags(0).index("--parent-corpus") + 1])
        self.assertEqual(sha256(corpus.read_bytes()).hexdigest(), "33ee233bc689e6c1d6e3add3ad7b6191731937702b95b9a7f9abd22e470df45c")
        self.assertIsNone(self.stages[1][2])  # SFT starts from a fresh LoRA, not from T47.
        self.assertEqual(self.stages[1][1], self.stages[3][2])
        self.assertEqual(record["parent_adapter_file_sha256"], sha256(b"simulated").hexdigest())
        self.assertEqual(record["sft_corpus"]["examples"], 1037)
        self.assertEqual(record["sft_corpus"]["by_template"],
                         {"DD + DD": 300, "DD - DD": 300, "DD * D": 42, "DD + D * D": 300,
                          "(DD - DD) * D": 95, "DD * DD - DD": 0})
        self.assertEqual((record["settings"]["steps"], record["settings"]["group_size"], record["settings"]["mlp_rank"]),
                         (450, 16, 2))
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0450")
        self.assertEqual(set(record["format_adoption"]), {"sft", "final"})
        self.assertEqual(record["format_adoption"]["final"]["DD * DD - DD"],
                         {"questions": 50, "fine_shape": 0, "unfinished": 0})
        self.assertTrue((self.root / "configs" / record["run_id"] / "fine_steps.py").is_file())

    def test_t65_fills_in_with_t61_then_follows_its_recipe(self):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        (self.root / "configs").mkdir(parents=True, exist_ok=True)
        os.symlink(result / "configs" / t61, self.root / "configs" / t61)
        (self.root / "evaluations/validation").mkdir(parents=True, exist_ok=True)  # T61 is also the paired control.
        os.symlink(result / "evaluations/validation" / t61, self.root / "evaluations/validation" / t61)
        adapter = self.root / "checkpoints" / t61 / "adapter"
        self.save(adapter)
        (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}))
        self.correct = self.final_checkpoint
        t60 = "12-05-23-28_C_sft-grpo-T60-fromT36-clean-partials"
        os.symlink(result / "configs" / t60, self.root / "configs" / t60)
        with self.assertRaisesRegex(ValueError, "reads a saved T61 run, not T60"):
            self.task("C", "T65", source_id=t60, change="split-subtraction")
        self.collection_gate = False
        with self.assertRaisesRegex(RuntimeError, "T65 collection gate not met"):
            self.task("C", "T65", source_id=t61, change="split-subtraction")
        self.assertEqual([s[0] for s in self.stages], ["collect"])
        self.collection_gate = True
        with self.assertRaisesRegex(RuntimeError, "below the pre-registered 285"):
            self.task("C", "T65", source_id=t61, change="split-subtraction")
        self.correct = lambda flags: True
        record = self.task("C", "T65", source_id=t61, control_ids=[t61], change="split-subtraction")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T65-fromT61-split-subtraction(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict", "grpo", "predict"])
        self.assertEqual(self.stages[0][2], adapter)
        corpus = Path(self.flags(0)[self.flags(0).index("--parent-corpus") + 1])
        self.assertEqual(sha256(corpus.read_bytes()).hexdigest(),
                         "6217d53683057fb654633211c947fa83d79f0bf68479e3719a36732e07327903")
        self.assertIsNone(self.stages[1][2])  # SFT starts from a fresh LoRA, not from T61.
        self.assertEqual(self.stages[1][1], self.stages[3][2])
        self.assertEqual(record["sft_corpus"]["examples"], 1500)
        self.assertEqual(record["sft_corpus"]["by_template"]["DD * DD - DD"], 0)
        self.assertEqual(json.loads(json.dumps(record["settings"])),
                         json.loads((result / "configs" / t61 / "run.json").read_text())["settings"])
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0450")
        self.assertEqual(record["format_adoption"]["final"],
                         {"DD * DD - DD": {"questions": 50, "split_shape": 0, "unfinished": 0}})
        for name in ("fill_in.py", "fill_in_subtraction.py"):
            self.assertTrue((self.root / "configs" / record["run_id"] / name).is_file())
        # The replication changes only the seed, which must be named in the run, and pairs with both parents.
        for seed, change in ((43, "split-subtraction"), (43, ""), (44, "seed44"), (42, "seed43")):
            with self.assertRaisesRegex(ValueError, "seed 43 under a CHANGE ending in seed43"):
                self.task("C", "T65", source_id=t61, seed=seed, change=change)
        repeat = self.task("C", "T65", source_id=t61, seed=43, change="seed43", control_ids=[t61, record["run_id"]])
        self.assertRegex(repeat["run_id"], r"_C_sft-grpo-T65-fromT61-seed43(?:-r\d+)?$")
        for index, stage in enumerate(["collect", "sft", "predict", "grpo", "predict"]):
            self.assertEqual(self.stages[index][0], stage)
            if stage != "predict":
                self.assertEqual(self.flags(index)[self.flags(index).index("--seed") + 1], "43")
        self.assertEqual((repeat["seed"], repeat["pending_control_tasks"]), (43, []))
        self.assertTrue((self.root / "evaluations/validation" / repeat["run_id"] / "controls" / record["run_id"]
                         / "training-effect.json").is_file())
        self.assertEqual(repeat["settings"], record["settings"])
        self.assertEqual(repeat["controls"], [t61, record["run_id"]])

    def test_t119_continues_t116_seed43_with_the_distance_reward(self):
        result = ARCHIVE.parent / "result"
        t116 = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t116, self.root / sub / t116)
        (self.root / "logs" / t116).mkdir(parents=True)
        os.symlink(result / "logs" / t116 / "grpo", self.root / "logs" / t116 / "grpo")
        adapter = self.root / "checkpoints" / t116 / "adapter"
        self.save(adapter)
        self.correct = self.final_checkpoint
        record = self.task("E", "T119", source_id=t116, control_ids=[t116], change="replay-distance")
        self.assertRegex(record["run_id"], r"_E_training-curriculum-T119-fromT116-replay-distance(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["grpo", "predict"])
        self.assertEqual(self.stages[0][2], adapter)  # GRPO continues T116 seed 43's final adapter.
        schedule = json.loads((self.root / "configs" / record["run_id"] / "prompt-schedule.json").read_text())
        self.assertEqual(len(schedule), 100)
        self.assertEqual(record["sampling_design"]["source"], t116)
        self.assertEqual((record["settings"]["scale_rewards"], record["settings"]["reward"]),
                         (False, "wrong_group_distance"))
        self.assertEqual(self.flags(0)[self.flags(0).index("--step-arm") + 1], "reference")
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0100")

    def test_t127_continues_t124_with_the_correctness_reward(self):
        result = ARCHIVE.parent / "result"
        t124 = "12-09-10-08_C_sft-grpo-T124-fromT121-unscaled-correctness"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t124, self.root / sub / t124)
        (self.root / "logs" / t124).mkdir(parents=True)
        os.symlink(result / "logs" / t124 / "grpo", self.root / "logs" / t124 / "grpo")
        adapter = self.root / "checkpoints" / t124 / "adapter"
        self.save(adapter)
        self.correct = self.final_checkpoint
        record = self.task("E", "T127", source_id=t124, control_ids=[t124], change="focused-correctness")
        self.assertRegex(record["run_id"], r"_E_training-curriculum-T127-fromT124-focused-correctness(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["grpo", "predict"])
        self.assertEqual(self.stages[0][2], adapter)  # GRPO continues T124's final adapter.
        schedule = json.loads((self.root / "configs" / record["run_id"] / "prompt-schedule.json").read_text())
        self.assertEqual(len(schedule), 100)
        self.assertEqual(record["sampling_design"]["source"], t124)
        self.assertEqual((record["settings"]["scale_rewards"], record["settings"]["reward"]), (True, "correctness"))
        self.assertEqual(self.flags(0)[self.flags(0).index("--step-arm") + 1], "reference")
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0100")

    def test_t128_continues_t116_seed43_with_the_correctness_reward(self):
        result = ARCHIVE.parent / "result"
        t116 = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t116, self.root / sub / t116)
        (self.root / "logs" / t116).mkdir(parents=True)
        os.symlink(result / "logs" / t116 / "grpo", self.root / "logs" / t116 / "grpo")
        adapter = self.root / "checkpoints" / t116 / "adapter"
        self.save(adapter)
        self.correct = self.final_checkpoint
        record = self.task("E", "T128", source_id=t116, control_ids=[t116], change="focused-correctness")
        self.assertRegex(record["run_id"], r"_E_training-curriculum-T128-fromT116-focused-correctness(?:-r\d+)?$")
        self.assertEqual(self.stages[0][2], adapter)  # GRPO continues T116 seed 43's final adapter.
        self.assertEqual((record["settings"]["scale_rewards"], record["settings"]["reward"]), (True, "correctness"))
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0100")

    def test_t120_collects_t116s_format_with_t116_then_follows_t116s_recipe(self):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        t116, t116_s42 = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43", "12-07-20-23_C_sft-grpo-T116-fromT61-hundred-complement"
        for run in (t61, t116, t116_s42):
            for sub in ("configs", "evaluations/validation"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
                os.symlink(result / sub / run, self.root / sub / run)
        adapter = self.root / "checkpoints" / t116 / "adapter"
        self.save(adapter)
        with self.assertRaisesRegex(ValueError, "reads a saved T116 run, not T61"):
            self.task("C", "T120", source_id=t61, change="self-collected")
        self.correct = lambda flags: True
        record = self.task("C", "T120", source_id=t116, control_ids=[t61, t116_s42, t116], change="self-collected")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T120-fromT116-self-collected(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict", "grpo", "predict"])
        self.assertEqual(self.stages[0][2], adapter)  # T116 seed 43's final adapter collects.
        self.assertIsNone(self.stages[1][2])  # A fresh LoRA, as in T116.
        self.assertEqual(self.collected_with, "fill_in_complement_self")
        flags = self.flags(0)
        self.assertEqual(Path(flags[flags.index("--parent-corpus") + 1]),
                         self.root / "configs" / t61 / "sft-examples.jsonl")  # T116's own T61 corpus.
        for name in workflow.format_tools("fill_in_complement_self"):
            self.assertTrue((self.root / "configs" / record["run_id"] / name).is_file())
        saved = json.loads((result / "configs" / t116 / "run.json").read_text())
        self.assertEqual(json.loads(json.dumps(record["settings"])), saved["settings"])
        self.assertEqual(record["sft_settings"]["epochs"], 1)
        self.assertEqual(record["format_adoption"]["final"],
                         {"DD * DD - DD": {"questions": 50, "complement_shape": 0, "unfinished": 0}})
        repeat = self.task("C", "T120", source_id=t116, seed=43, change="seed43",
                           control_ids=[t61, t116, record["run_id"]])
        self.assertRegex(repeat["run_id"], r"-T120-fromT116-seed43(?:-r\d+)?$")

    def test_t121_recollects_t61s_format_with_t115_then_follows_t61s_recipe(self):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        t115, t115_s42 = "12-07-22-30_E_training-curriculum-T115-fromT61-seed43", "12-07-19-23_E_training-curriculum-T115-fromT61-focused-replay"
        for run in (t61, t115, t115_s42):
            for sub in ("configs", "evaluations/validation"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
                os.symlink(result / sub / run, self.root / sub / run)
        adapter = self.root / "checkpoints" / t115 / "adapter"
        self.save(adapter)
        with self.assertRaisesRegex(ValueError, "reads a saved T115 run, not T61"):
            self.task("C", "T121", source_id=t61, change="recollected")
        self.correct = lambda flags: True
        record = self.task("C", "T121", source_id=t115, control_ids=[t61, t115_s42, t115], change="recollected")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T121-fromT115-recollected(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict", "grpo", "predict"])
        self.assertEqual(self.stages[0][2], adapter)  # T115 seed 43's final adapter collects.
        self.assertIsNone(self.stages[1][2])  # A fresh LoRA, as in T61.
        self.assertEqual(self.collected_with, "fill_in_partials")
        flags = self.flags(0)
        self.assertEqual(Path(flags[flags.index("--parent-corpus") + 1]),
                         self.root / "configs" / t61 / "sft-examples.jsonl")  # T115's own T61 corpus.
        for name in workflow.format_tools("fill_in_partials"):
            self.assertTrue((self.root / "configs" / record["run_id"] / name).is_file())
        saved = json.loads((result / "configs" / t61 / "run.json").read_text())
        self.assertEqual(json.loads(json.dumps(record["settings"])), saved["settings"])
        self.assertEqual(record["sft_settings"]["epochs"], 1)
        # The stand-in collection covers no hard question, so T61's traces in the shape fill them in (fallback).
        self.assertEqual(record["sft_corpus"]["by_template"]["DD * DD - DD"], 270)
        repeat = self.task("C", "T121", source_id=t115, seed=43, change="seed43",
                           control_ids=[t61, t115, record["run_id"]])
        self.assertRegex(repeat["run_id"], r"-T121-fromT115-seed43(?:-r\d+)?$")

    def test_t122_routes_the_saved_corpora_then_follows_t61s_recipe(self):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        t121 = "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"
        t120 = "12-09-00-52_C_sft-grpo-T120-fromT116-self-collected"
        t115 = "12-07-22-30_E_training-curriculum-T115-fromT61-seed43"
        for run in (t61, t115, t120, t121):
            for sub in ("configs", "evaluations/validation"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
                os.symlink(result / sub / run, self.root / sub / run)
        adapter = self.root / "checkpoints" / t121 / "adapter"
        self.save(adapter)
        with self.assertRaisesRegex(ValueError, "reads a saved T121 run, not T120"):
            self.task("C", "T122", source_id=t120, change="hundreds-routed")
        self.correct = lambda flags: True
        record = self.task("C", "T122", source_id=t121, control_ids=[t120, t121], change="hundreds-routed")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T122-fromT121-hundreds-routed(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict", "grpo", "predict"])
        self.assertIsNone(self.stages[1][2])  # A fresh LoRA.
        self.assertEqual(self.collected_with, "fill_in_routed")
        flags = self.flags(0)
        self.assertEqual(Path(flags[flags.index("--parent-corpus") + 1]),
                         self.root / "configs" / t61 / "sft-examples.jsonl")  # Found through T121 → T115 → T61.
        for name in workflow.format_tools("fill_in_routed"):
            self.assertTrue((self.root / "configs" / record["run_id"] / name).is_file())
        self.assertEqual(json.loads(json.dumps(record["settings"])),
                         json.loads((result / "configs" / t61 / "run.json").read_text())["settings"])

    def test_t125_stops_before_grpo_when_a_branch_is_not_learnt(self):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        t121 = "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"
        t115 = "12-07-22-30_E_training-curriculum-T115-fromT61-seed43"
        for run in (t61, t115, t121):
            for sub in ("configs", "evaluations/validation"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
                os.symlink(result / sub / run, self.root / sub / run)
        self.save(self.root / "checkpoints" / t121 / "adapter")
        self.correct = lambda flags: True
        with self.assertRaisesRegex(RuntimeError, "T125 SFT kept the borrow branch's shape on 0/"):
            self.task("C", "T125", source_id=t121, control_ids=[t121], change="borrow-routed")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict"])  # No GRPO.
        self.assertEqual(self.collected_with, "fill_in_borrow_routed")
        self.assertEqual(json.loads(self.flags(1)[self.flags(1).index("--parameters") + 1]) if "--parameters" in self.flags(1) else {}, {})

    def test_t126_runs_grpo_from_t123s_saved_sft_adapter(self):
        result = ARCHIVE.parent / "result"
        t123 = "12-09-12-02_C_sft-grpo-T123-fromT120-merged-complement"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t123, self.root / sub / t123)
        sft = self.root / "checkpoints" / t123 / "sft-adapter"
        self.save(sft)
        self.correct = self.final_checkpoint
        record = self.task("C", "T126", source_id=t123, control_ids=[t123], change="unscaled-correctness")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T126-fromT123-unscaled-correctness(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["grpo", "predict"])  # No new SFT.
        self.assertEqual(self.stages[0][2], sft)  # GRPO starts from T123's own SFT adapter.
        self.assertEqual((record["sft_run"], record["settings"]["scale_rewards"], record["settings"]["reward"]),
                         (t123, False, "correctness"))
        self.assertTrue((self.root / "evaluations/validation" / record["run_id"] / "compared-to-sft.json").is_file())

    def test_t124_runs_grpo_from_t121s_saved_sft_adapter(self):
        result = ARCHIVE.parent / "result"
        t121 = "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t121, self.root / sub / t121)
        sft = self.root / "checkpoints" / t121 / "sft-adapter"
        self.save(sft)
        self.correct = self.final_checkpoint
        record = self.task("C", "T124", source_id=t121, control_ids=[t121], change="unscaled-correctness")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T124-fromT121-unscaled-correctness(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["grpo", "predict"])  # No new SFT.
        self.assertEqual(self.stages[0][2], sft)  # GRPO starts from T121's own SFT adapter.
        self.assertEqual((record["sft_run"], record["reward_arm"]), (t121, "reference"))
        self.assertEqual(record["sft_adapter_file_sha256"],
                         sha256((sft / "adapter_model.safetensors").read_bytes()).hexdigest())
        self.assertEqual((record["settings"]["scale_rewards"], record["settings"]["reward"]), (False, "correctness"))
        flags = self.flags(0)
        self.assertEqual(flags[flags.index("--step-arm") + 1], "reference")
        self.assertTrue((self.root / "evaluations/validation" / record["run_id"] / "compared-to-sft.json").is_file())
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0450")

    def test_t129_runs_a_multiply_subtract_schedule_from_t121s_saved_sft_adapter(self):
        result = ARCHIVE.parent / "result"
        t121 = "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t121, self.root / sub / t121)
        sft = self.root / "checkpoints" / t121 / "sft-adapter"
        self.save(sft)
        self.correct = self.final_checkpoint
        record = self.task("E", "T129", source_id=t121, control_ids=[t121], change="subtract-focus")
        self.assertRegex(record["run_id"], r"_E_training-curriculum-T129-fromT121-subtract-focus(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["grpo", "predict"])  # No new SFT.
        self.assertEqual(self.stages[0][2], sft)  # GRPO starts from T121's own SFT adapter.
        self.assertEqual((record["sft_run"], record["reward_arm"]), (t121, "reference"))
        schedule = json.loads((self.root / "configs" / record["run_id"] / "prompt-schedule.json").read_text())
        self.assertEqual(len(schedule), 200)
        self.assertEqual(record["sampling_design"]["multiply_subtract_passes"], 4)
        self.assertEqual((record["settings"]["scale_rewards"], record["settings"]["reward"]), (False, "correctness"))
        self.assertTrue((self.root / "evaluations/validation" / record["run_id"] / "compared-to-sft.json").is_file())
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0200")

    def test_t130_runs_t129s_recipe_only_from_a_t121_whose_lineage_left_q11_unread(self):
        import clean_lineage
        result = ARCHIVE.parent / "result"
        t121 = "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"
        fresh = "12-10-05-00_C_sft-grpo-T121-fromT115-fresh-root"
        chain = (("12-10-01-00_C_sft-grpo-T60-fromT36-fresh-partials", "T60", clean_lineage.T36_RUN, "fresh-partials", 42),
                 ("12-10-02-00_C_sft-grpo-T61-fromT60-fresh-root", "T61", "12-10-01-00_C_sft-grpo-T60-fromT36-fresh-partials",
                  "fresh-root", 42),
                 ("12-10-03-00_E_training-curriculum-T115-fromT61-fresh-seed43", "T115",
                  "12-10-02-00_C_sft-grpo-T61-fromT60-fresh-root", "fresh-seed43", 43))
        for run_id, task, source, change, seed in chain:
            (self.root / "configs" / run_id).mkdir(parents=True)
            workflow.write_json(self.root / "configs" / run_id / "run.json",
                                {"schema": 1, "run_id": run_id, "task": task, "source_run": source, "status": "complete",
                                 "kind": "training", "change": change, "seed": seed,
                                 **({"collection": {"q11_archive_read": False}} if task == "T60" else {})})
        meta = json.loads((result / "configs" / t121 / "run.json").read_text())
        meta.update(run_id=fresh, sft_run=fresh, source_run=chain[-1][0], change="fresh-root")
        (self.root / "configs" / fresh).mkdir(parents=True)
        workflow.write_json(self.root / "configs" / fresh / "run.json", meta)
        (self.root / "evaluations/validation").mkdir(parents=True, exist_ok=True)
        os.symlink(result / "evaluations/validation" / t121, self.root / "evaluations/validation" / fresh)
        for run_id in (fresh, t121):
            self.save(self.root / "checkpoints" / run_id / "sft-adapter")
        os.symlink(result / "configs" / t121, self.root / "configs" / t121)
        self.correct = self.final_checkpoint
        with self.assertRaisesRegex(ValueError, "did not read Q11's archive"):
            self.task("E", "T130", source_id=t121, change="clean-root")  # T129's own T121 descends from Q11.
        record = self.task("E", "T130", source_id=fresh, change="clean-root")
        self.assertRegex(record["run_id"], r"_E_training-curriculum-T130-fromT121-clean-root(?:-r\d+)?$")
        self.assertEqual(self.stages[0][2], self.root / "checkpoints" / fresh / "sft-adapter")
        self.assertEqual(record["sampling_design"]["multiply_subtract_passes"], 4)
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0200")

    def test_t123_assembles_the_t116_corpora_then_follows_t116s_recipe(self):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        t120 = "12-09-00-52_C_sft-grpo-T120-fromT116-self-collected"
        t116, t116_s42 = "12-07-23-36_C_sft-grpo-T116-fromT61-seed43", "12-07-20-23_C_sft-grpo-T116-fromT61-hundred-complement"
        for run in (t61, t116, t116_s42, t120):
            for sub in ("configs", "evaluations/validation"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
                os.symlink(result / sub / run, self.root / sub / run)
        adapter = self.root / "checkpoints" / t120 / "adapter"
        self.save(adapter)
        with self.assertRaisesRegex(ValueError, "reads a saved T120 run, not T116"):
            self.task("C", "T123", source_id=t116, change="merged-complement")
        self.correct = lambda flags: True
        record = self.task("C", "T123", source_id=t120, control_ids=[t116_s42, t116, t120], change="merged-complement")
        self.assertRegex(record["run_id"], r"_C_sft-grpo-T123-fromT120-merged-complement(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict", "grpo", "predict"])
        self.assertIsNone(self.stages[1][2])  # A fresh LoRA, as in T116.
        self.assertEqual(self.collected_with, "fill_in_complement_merged")
        flags = self.flags(0)
        self.assertEqual(Path(flags[flags.index("--parent-corpus") + 1]),
                         self.root / "configs" / t61 / "sft-examples.jsonl")  # Found through T120 → T116 → T61.
        for name in workflow.format_tools("fill_in_complement_merged"):
            self.assertTrue((self.root / "configs" / record["run_id"] / name).is_file())
        self.assertEqual(json.loads(json.dumps(record["settings"])),
                         json.loads((result / "configs" / t120 / "run.json").read_text())["settings"])

    def test_t115_continues_t61_on_its_focused_replay_schedule(self):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t61, self.root / sub / t61)
        (self.root / "logs" / t61).mkdir(parents=True)
        os.symlink(result / "logs" / t61 / "grpo", self.root / "logs" / t61 / "grpo")
        adapter = self.root / "checkpoints" / t61 / "adapter"
        self.save(adapter)
        self.correct = self.final_checkpoint
        with self.assertRaisesRegex(ValueError, "needs an exact source run ID"):
            self.task("E", "T115", change="focused-replay")
        record = self.task("E", "T115", source_id=t61, control_ids=[t61], change="focused-replay")
        self.assertRegex(record["run_id"], r"_E_training-curriculum-T115-fromT61-focused-replay(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["grpo", "predict"])
        self.assertEqual(self.stages[0][2], adapter)  # GRPO continues T61's final adapter.
        schedule = json.loads((self.root / "configs" / record["run_id"] / "prompt-schedule.json").read_text())
        self.assertEqual((len(schedule), record["sampling_design"]["ms_focus"]), (100, 111))
        self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0100")
        flags = self.flags(0)
        self.assertEqual(flags[flags.index("--step-arm") + 1], "reference")
        self.assertEqual(len(json.loads(Path(flags[flags.index("--pool") + 1]).read_text())), 1800)
        self.assertEqual(record["reward_arm"], "reference")
        self.assertEqual(record["parent_adapter_file_sha256"],
                         sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest())
        t60 = "12-05-23-28_C_sft-grpo-T60-fromT36-clean-partials"
        os.symlink(result / "configs" / t60, self.root / "configs" / t60)
        with self.assertRaisesRegex(ValueError, "reads a saved T61 run, not T60"):
            self.task("E", "T115", source_id=t60, change="focused-replay")
        for seed, change, parameters in ((43, "focused-replay", None), (43, "", None), (42, "seed43", None),
                                         (44, "seed44", None), (42, "focused-replay", {"steps": 50})):
            with self.assertRaisesRegex(ValueError, "seed 43 under a CHANGE ending in seed43"):
                self.task("E", "T115", source_id=t61, seed=seed, change=change, parameters=parameters)
        repeat = self.task("E", "T115", source_id=t61, seed=43, change="seed43", control_ids=[t61, record["run_id"]])
        self.assertRegex(repeat["run_id"], r"-T115-fromT61-seed43(?:-r\d+)?$")
        self.assertEqual(self.flags(0)[self.flags(0).index("--seed") + 1], "43")
        repeat_schedule = json.loads((self.root / "configs" / repeat["run_id"] / "prompt-schedule.json").read_text())
        self.assertEqual(len(repeat_schedule), 100)
        self.assertNotEqual(repeat_schedule, schedule)
        self.assertEqual((repeat["seed"], repeat["pending_control_tasks"]), (43, []))
        for control in (t61, record["run_id"]):
            self.assertTrue((self.root / "evaluations/validation" / repeat["run_id"] / "controls" / control
                             / "training-effect.json").is_file())

    def probe_then_train(self, probe, task, module, change, shape_key, sft_epochs=1):
        result = ARCHIVE.parent / "result"
        t61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
        for sub in ("configs", "evaluations/validation"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            os.symlink(result / sub / t61, self.root / sub / t61)
        adapter = self.root / "checkpoints" / t61 / "adapter"
        self.save(adapter)
        (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}))
        self.correct = self.final_checkpoint
        probe_record = self.task("F", probe, source_id=t61, expected_parent="T61", change="format-probe")
        self.assertRegex(probe_record["run_id"], rf"_F_prompt-generation-{probe}-fromT61-format-probe(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect"])  # Collection only, no training.
        self.assertEqual((self.collected_with, probe_record["probed_format"]), (module, task))
        self.assertEqual(self.stages[0][2], adapter)
        self.assertIn("gate_passed", probe_record["collection"])
        self.assertIsNone(probe_record["predictions"])
        for name in workflow.format_tools(module):  # The engine, the format and any format it builds on.
            self.assertTrue((self.root / "configs" / probe_record["run_id"] / name).is_file())
        t60 = "12-05-23-28_C_sft-grpo-T60-fromT36-clean-partials"
        os.symlink(result / "configs" / t60, self.root / "configs" / t60)
        for kwargs, message in (({"source_id": t60}, "reads a saved T61 run, not T60"),
                                ({"source_id": t61, "control_ids": [t61]}, "Invalid comparison"),
                                ({"source_id": t61, "parameters": {"prompt": "starter"}}, "Evaluation uses")):
            with self.assertRaisesRegex(ValueError, message):
                self.task("F", probe, change="format-probe", **kwargs)
        self.assertEqual(self.task("F", probe, source_id=t61, seed=43, change="format-probe")["seed"], 43)
        self.assertEqual(self.flags(0)[self.flags(0).index("--seed") + 1], "43")
        self.collection_gate = False
        with self.assertRaisesRegex(RuntimeError, f"{task} collection gate not met"):
            self.task("C", task, source_id=t61, change=change)
        self.collection_gate = True
        with self.assertRaisesRegex(RuntimeError, "below the pre-registered 285"):
            self.task("C", task, source_id=t61, change=change)
        self.correct = lambda flags: True
        record = self.task("C", task, source_id=t61, control_ids=[t61], change=change)
        for name in workflow.format_tools(module):
            self.assertTrue((self.root / "configs" / record["run_id"] / name).is_file())
        self.assertRegex(record["run_id"], rf"_C_sft-grpo-{task}-fromT61-{change}(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["collect", "sft", "predict", "grpo", "predict"])
        self.assertIsNone(self.stages[1][2])  # Fresh LoRA, as in T61 and T65.
        # T61's recipe; only the SFT length may differ (T118 keeps T117 sft3's three epochs).
        self.assertEqual({**json.loads(json.dumps(record["settings"])), "sft_epochs": 1},
                         json.loads((result / "configs" / t61 / "run.json").read_text())["settings"])
        self.assertEqual((record["settings"]["sft_epochs"], record["sft_settings"]["epochs"]), (sft_epochs, sft_epochs))
        self.assertEqual(record["format_adoption"]["final"],
                         {"DD * DD - DD": {"questions": 50, shape_key: 0, "unfinished": 0}})
        for seed, run_change, parameters in ((43, change, None), (42, "seed43", None), (44, "seed44", None),
                                             (42, change, {"steps": 50})):
            with self.assertRaisesRegex(ValueError, "seed 43 under a CHANGE ending in seed43"):
                self.task("C", task, source_id=t61, seed=seed, change=run_change, parameters=parameters)
        repeat = self.task("C", task, source_id=t61, seed=43, change="seed43", control_ids=[t61, record["run_id"]])
        self.assertRegex(repeat["run_id"], rf"-{task}-fromT61-seed43(?:-r\d+)?$")
        self.assertTrue(all(self.flags(i)[self.flags(i).index("--seed") + 1] == "43" for i in (0, 1, 3)))
        # A longer SFT is the one override a fresh-LoRA trace task takes, under its own suffix; GRPO is unchanged.
        with self.assertRaisesRegex(ValueError, "Set a distinct CHANGE suffix"):
            self.task("C", task, source_id=t61, change=change, parameters={"sft_epochs": 3})
        longer = self.task("C", task, source_id=t61, change="sft3", parameters={"sft_epochs": 3},
                           control_ids=[t61, record["run_id"]])
        self.assertRegex(longer["run_id"], rf"-{task}-fromT61-sft3(?:-r\d+)?$")
        self.assertEqual((longer["settings"]["sft_epochs"], longer["sft_settings"]["epochs"]), (3, 3))
        self.assertEqual({k: v for k, v in longer["settings"].items() if k != "sft_epochs"},
                         {k: v for k, v in record["settings"].items() if k != "sft_epochs"})
        self.assertEqual(json.loads(self.flags(1)[self.flags(1).index("--parameters") + 1]), {"sft_epochs": 3})
        again = self.task("C", task, source_id=t61, seed=43, change="sft3-seed43", parameters={"sft_epochs": 3})
        self.assertEqual((again["seed"], again["sft_settings"]["epochs"]), (43, 3))
        # GRPO's sampling temperature and learning rate are the other two overrides; nothing else changes.
        cooler = self.task("C", task, source_id=t61, change="t07-lr1e5", parameters={"temperature": 0.7, "lr": 1e-5})
        self.assertEqual((cooler["settings"]["temperature"], cooler["settings"]["lr"]), (0.7, 1e-5))
        self.assertEqual({k: v for k, v in cooler["settings"].items() if k not in ("temperature", "lr")},
                         {k: v for k, v in record["settings"].items() if k not in ("temperature", "lr")})
        self.assertEqual(json.loads(self.flags(3)[self.flags(3).index("--parameters") + 1]), {"temperature": 0.7, "lr": 1e-5})

    def test_q26_probes_t116_collection_then_t116_follows_t61_recipe(self):
        self.probe_then_train("Q26", "T116", "fill_in_complement", "hundred-complement", "complement_shape")

    def test_q27_probes_t117_collection_then_t117_follows_t61_recipe(self):
        self.probe_then_train("Q27", "T117", "fill_in_chunks", "digit-chunks", "chunk_shape")

    def test_q28_probes_t118_collection_then_t118_follows_t61_recipe(self):
        self.probe_then_train("Q28", "T118", "fill_in_fixed_chunks", "fixed-chunks", "fixed_chunk_shape", sft_epochs=3)

    def test_q25_runs_the_submission_decoder_on_training_questions(self):
        run = self.task("C", "T03", change="grpo150-seed42")
        with self.assertRaisesRegex(ValueError, "needs an exact source run ID"):
            self.task("F", "Q25")
        record = self.task("F", "Q25", source_id=run["run_id"], expected_parent="T03", change="greedy-train")
        self.assertRegex(record["run_id"], r"_F_prompt-generation-Q25-fromT03-greedy-train(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["predict"])
        flags = self.flags(0)
        self.assertEqual(flags[flags.index("--split") + 1], "train")
        self.assertEqual(Path(flags[flags.index("--adapter") + 1]), self.root / "checkpoints" / run["run_id"] / "adapter")
        predictions = Path(record["predictions"])
        self.assertEqual(predictions, self.root / "evaluations/train" / record["run_id"] / "predictions.csv")
        self.assertEqual(json.loads(predictions.with_suffix(".metrics.json").read_text())["all"]["rows"], 1800)
        self.assertEqual(flags[flags.index("--prompt") + 1], run["prompt"])
        self.assertIn(record["inference_dtype"], ("bf16", "fp32"))
        self.assertTrue(predictions.with_suffix(".errors.jsonl").is_file())
        for kwargs in ({"parameters": {"prompt": "starter"}}, {"expected_parent": "T02"}):
            with self.assertRaises(ValueError):
                self.task("F", "Q25", source_id=run["run_id"], change="greedy-train", **kwargs)

    def test_q29_decodes_one_adapter_with_both_repetition_penalties(self):
        run = self.task("C", "T03", change="grpo150-seed42")
        record = self.task("F", "Q29", source_id=run["run_id"], expected_parent="T03", change="repetition-penalty")
        self.assertRegex(record["run_id"], r"_F_prompt-generation-Q29-fromT03-repetition-penalty(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["predict"] * 4)
        seen = []
        for index in range(4):
            flags = self.flags(index)
            seen.append((flags[flags.index("--repetition-penalty") + 1], flags[flags.index("--split") + 1]))
            self.assertEqual(Path(flags[flags.index("--adapter") + 1]), self.root / "checkpoints" / run["run_id"] / "adapter")
            self.assertEqual(flags[flags.index("--prompt") + 1], run["prompt"])
        self.assertEqual(seen, [("1.0", "validation"), ("1.0", "train"), ("1.1", "validation"), ("1.1", "train")])
        for split, rows in (("validation", 300), ("train", 1800)):
            folder = self.root / "evaluations" / split / record["run_id"]
            for penalty in ("1.0", "1.1"):
                path = folder / f"penalty-{penalty}" / "predictions.csv"
                self.assertEqual(json.loads(path.with_suffix(".metrics.json").read_text())["all"]["rows"], rows)
                self.assertTrue(path.with_suffix(".errors.jsonl").is_file())
            self.assertIn("mcnemar_p_value", json.loads((folder / "penalty-1.0-vs-1.1.json").read_text()))
            self.assertEqual(set(record["repetition_penalty"][f"{split} 1.0 vs 1.1"]),
                             {"corrected", "newly_missed", "mcnemar_p_value"})
        self.assertIn(record["inference_dtype"], ("bf16", "fp32"))
        with self.assertRaises(ValueError):
            self.task("F", "Q29", source_id=run["run_id"], change="repetition-penalty", parameters={"prompt": "starter"})

    def test_q31_decodes_validation_in_fp32_and_fp16_against_the_saved_predictions(self):
        run = self.task("C", "T03", change="grpo150-seed42")
        record = self.task("F", "Q31", source_id=run["run_id"], change="dtype-check")  # Any training run's task.
        self.assertRegex(record["run_id"], r"_F_prompt-generation-Q31-fromT03-dtype-check(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["predict"] * 2)
        for index, dtype in enumerate(("fp32", "fp16")):
            flags = self.flags(index)
            self.assertEqual((flags[flags.index("--dtype") + 1], flags[flags.index("--split") + 1]), (dtype, "validation"))
            self.assertEqual(Path(flags[flags.index("--adapter") + 1]), self.root / "checkpoints" / run["run_id"] / "adapter")
            self.assertEqual(flags[flags.index("--prompt") + 1], run["prompt"])
            folder = self.root / "evaluations/validation" / record["run_id"] / dtype
            self.assertIn("mcnemar_p_value", json.loads((folder / "versus-saved.json").read_text()))
        check = record["dtype_check"]
        self.assertEqual(set(check), {"saved", "fp32", "fp16"})
        self.assertEqual(set(check["fp32"]), {"correct", "invalid", "corrected", "newly_missed", "corrected_ids",
                                              "newly_missed_ids"})

    def test_q30_probes_a_self_check_on_a_saved_adapter(self):
        run = self.task("C", "T03", change="grpo150-seed42")
        record = self.task("F", "Q30", source_id=run["run_id"], expected_parent="T03", change="verify-probe")
        self.assertRegex(record["run_id"], r"_F_prompt-generation-Q30-fromT03-verify-probe(?:-r\d+)?$")
        self.assertEqual([s[0] for s in self.stages], ["probe"])
        flags = self.flags(0)
        self.assertEqual(Path(flags[flags.index("--adapter") + 1]), self.root / "checkpoints" / run["run_id"] / "adapter")
        self.assertEqual(record["verify_probe"]["questions"], 300)
        self.assertIsNone(record["predictions"])
        for name in ("verify_probe.py", "fill_in.py", "clean_trace_filter.py"):
            self.assertTrue((self.root / "configs" / record["run_id"] / name).is_file())

    def test_featured_training_and_export_names(self):
        run = self.task("C", "T03", notebook_feature="warm", change="grpo150-seed42")
        self.assertTrue(run["run_id"].endswith("-T03-fromT00-warm-grpo150-seed42"))
        self.assertEqual((run["notebook_feature"], run["change"]), ("warm", "grpo150-seed42"))
        self.assertTrue(run["sft_evaluation_run"].endswith("-Q02-fromT03-warm-grpo150-seed42"))
        export = self.task("F", "Q01", source_id=run["run_id"], notebook_feature="")
        self.assertTrue(export["run_id"].endswith("-Q01-fromT03"))
        self.assertEqual(Path(export["predictions"]).name, export["run_id"] + "_submission.csv")

    def test_parameter_variants_and_notebook_parent(self):
        default = self.task("A", "T02", expected_parent="T00")
        variant = self.task("A", "T02", expected_parent="T00", change="grpo-600",
                            parameters={"steps": 600})
        self.assertIn("-T02-fromT00", default["run_id"])
        self.assertIn("-T02-fromT00-grpo-600", variant["run_id"])
        self.assertEqual(variant["settings"]["steps"], 600)
        command = self.stages[0][3]
        overrides = json.loads(command[command.index("--parameters") + 1])
        self.assertEqual(recipes.recipe("T02", overrides).steps, 600)
        for field in ("passes", "save_every"):
            with self.assertRaises(ValueError):
                recipes.recipe("T02", {field: 1})
        self.assertEqual(variant["parameter_overrides"], overrides)
        exported = self.task("F", "Q01", source_id=variant["run_id"], expected_parent="T02")
        self.assertIn("-Q01-fromT02", exported["run_id"])
        before = set((self.root / "configs").iterdir())
        for action in (
            lambda: self.task("F", "Q01", source_id=variant["run_id"], expected_parent="T03"),
            lambda: self.task("A", "T02", expected_parent="T01"),
            lambda: self.task("A", "T02", change="grpo-900", parameters={"steps": 600}),
            lambda: self.task("A", "T02", change="bad-rank", parameters={"rank": 100}),
            lambda: self.task("A", "T02", change="bad-field", parameters={"training_steps": 600}),
        ):
            with self.assertRaises(ValueError):
                action()
        self.assertEqual(before, set((self.root / "configs").iterdir()))

    def test_conditional_prompt_survives_sft_to_grpo_resume(self):
        parameters = {"prompt": recipes.CONDITIONAL_PROMPT}
        warm = self.task("C", "T03", change="conditional", parameters=parameters)
        self.assertEqual(warm["prompt_text"], recipes.prompt_for("{expression}", warm["prompt"])[0]["content"])
        for stage in ("sft", "grpo"):
            cmd = next(cmd for name, _, _, cmd in self.stages if name == stage)
            self.assertEqual(json.loads(cmd[cmd.index("--parameters") + 1]), parameters)
        resumed = self.task("C", "T03", source_id=warm["run_id"], change="continue", parameters=parameters)
        self.assertEqual(resumed["prompt_text"], warm["prompt_text"])
        with self.assertRaisesRegex(ValueError, "exact conditional"):
            self.task("C", "T03", source_id=warm["run_id"], change="different",
                      parameters={"prompt": "one_step_per_line"})

    def test_warm_start_variants_and_intermediate_prompt(self):
        warm = self.task("C", "T03", change="sft2-grpo150", parameters={"sft_epochs": 2})
        self.assertEqual(warm["sft_settings"]["updates"], 450)
        evaluation = self.task("F", "Q07", source_id=warm["run_id"], expected_parent="T03")
        self.assertEqual(self.stages[0][2].name, "adapter")
        self.assertIn("one_intermediate", self.stages[0][3])
        self.assertTrue(Path(evaluation["predictions"]).with_name("prompt-effect.json").is_file())
        self.assertIn("one intermediate calculation", recipes.prompt_for("2 + 3", "one_intermediate")[0]["content"])
        reuse = self.task("C", "T03", source_id=warm["run_id"], expected_parent="T03",
                          change="sft2-grpo900", parameters={"steps": 900})
        self.assertEqual(reuse["sft_settings"], warm["sft_settings"])
        self.assertEqual(reuse["settings"]["steps"], 900)
        self.assertEqual(self.stages[1][2].name, "sft-adapter")

    def test_matched_main_line_stages(self):
        reference = order = None
        for task, arms in recipes.MAIN_REWARD_ARMS.items():
            for arm in arms:
                controls = [reference] if reference else []
                if arm == "provided-label":
                    controls.append(order)
                record = self.task("D", task, change=arm, expected_parent="T21", control_ids=controls)
                if arm == "reference":
                    reference = record["run_id"]
                elif arm == "order":
                    order = record["run_id"]
                self.assertIsNone(self.stages[0][2])
                self.assertEqual(record["settings"]["steps"], 374)
                self.assertEqual(record["reward_arm"], arm)
                self.assertEqual(self.flags(0)[self.flags(0).index("--step-arm") + 1], arm)
                self.assertEqual([self.flags(i)[3] for i in (1, 2, 3)], ["holdout", "holdout", "validation"])
                self.assertEqual(record["prompt"], "one_step_per_line")
                self.assertEqual(record["greedy_max_new_tokens"], 128)

    def test_every_entry_and_its_sources(self):
        frozen = self.task("A","Q00")
        self.assertEqual(frozen["from_task"], "Q00")
        self.assertEqual(self.flags(0), ["--output", str(self.stages[0][1]), "--split", "validation", "--prompt", "starter"])
        completed = {"Q00": frozen}
        for task in ("Q03", "Q05"):
            completed[task] = self.task("G", task, control_ids=[frozen["run_id"]] if task == "Q03" else [])
        pending = [t for tasks in recipes.GROUPS.values() for t in tasks
                   if t.startswith("T") and t not in recipes.SOURCE_REQUIRED and t not in recipes.MAIN_REWARD_ARMS
                   and t not in recipes.SCRIPT_TRACE_TASKS]  # Paired against T129; routed in test_t131_script_traces.
        while pending:
            task = next(t for t in pending if all(c in completed for c in recipes.controls_for(t)))
            pending.remove(task)
            group = next(g for g, tasks in recipes.GROUPS.items() if task in tasks)
            if task in ("T48", "T49", "T50", "T51", "T52", "T53", "T56", "T57", "T58", "T59", "T62", "T63", "T64", "T66", "T67", "T68", "T69", "T70", "T71", "T72", "T73", "T74", "T75", "T76", "T77", "T78", "T79", "T80", "T81", "T82", "T83", "T84", "T85", "T86", "T87", "T88", "T89", "T90", "T91", "T92", "T93", "T94", "T95", "T96", "T97", "T98", "T99", "T100", "T101", "T102", "T103", "T104", "T105", "T106", "T107", "T108", "T109", "T110", "T111", "T112", "T113", "T114"):
                with self.assertRaisesRegex(ValueError, f"dedicated {task}"):
                    self.task(group, task)
                continue
            if task == "T61":
                with self.assertRaisesRegex(ValueError, "completed T60 run"):
                    self.task(group, task)
                continue
            settings = recipes.recipe(task)
            controls = [completed[k]["run_id"] for k in recipes.controls_for(task)]
            self.correct = self.final_checkpoint
            record = self.task(group, task, control_ids=controls)
            completed[task] = record
            parent = {"T00": "T00", **recipes.PARENTS}.get(task, "T00")
            self.assertTrue(record["run_id"].endswith(f"-{task}-from{parent}"))
            self.assertEqual((record["change"], record["parameter_overrides"]), ("", {}))
            self.assertEqual(record["pending_control_tasks"], [])
            self.assertEqual(record["greedy_max_new_tokens"], settings.greedy_tokens)
            stages = [s[0] for s in self.stages]
            if task in ("T03", "T28"):
                self.assertEqual(stages, ["sft","predict","grpo","predict"])
                self.assertEqual(self.stages[0][1], self.stages[1][2])
                self.assertEqual(self.stages[0][1], self.stages[2][2])
                self.assertIn(f"-Q02-from{task}",record["sft_evaluation_run"])
                self.assertEqual(record["sft_settings"]["lr"], 5e-5)
            elif task == "T45":
                self.assertEqual(stages, ["sft", "predict", "predict", "grpo", "predict", "predict", "predict"])
                self.assertEqual(self.stages[0][1], self.stages[1][2])
                self.assertEqual(self.stages[0][1], self.stages[2][2])
                self.assertEqual(self.stages[0][1], self.stages[3][2])
                self.assertEqual(record["sft_corpus"]["examples"], 1474)
                self.assertEqual(record["sft_corpus"]["by_template"]["DD * DD - DD"], 224)
                self.assertEqual(record["settings"]["group_size"], 16)
                self.assertEqual(record["settings"]["mlp_rank"], 2)
                self.assertEqual(record["settings"]["steps"], 374)
                self.assertTrue((self.root / "evaluations/validation" / record["run_id"] / "compared-to-sft.json").is_file())
                self.assertTrue(Path(record["error_traces"]).is_file())
            elif task == "T47":
                self.assertEqual(stages, ["sft", "predict", "grpo", "predict"])
                self.assertEqual(self.stages[0][1], self.stages[1][2])
                self.assertEqual(self.stages[0][1], self.stages[2][2])
                self.assertEqual(record["sft_corpus"]["examples"], 1792)
                self.assertEqual(record["sft_corpus"]["by_template"]["DD * DD - DD"], 292)
                self.assertEqual(record["sft_corpus"]["filter_policy"], "final_answer_only_plus_surface_format")
                self.assertEqual(record["settings"]["group_size"], 16)
                self.assertEqual(record["settings"]["mlp_rank"], 2)
                self.assertEqual(record["settings"]["steps"], 450)
                self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0450")
                self.assertTrue((self.root / "evaluations/validation" / record["run_id"] / "compared-to-sft.json").is_file())
                self.assertTrue(Path(record["error_traces"]).is_file())
            elif task == "T18":
                self.assertEqual(stages, ["grpo","predict","predict"])
                self.assertIn(completed["T00"]["run_id"], self.stages[-1][2].parts)
                self.assertEqual(self.stages[-1][3][-3], "without_example")
            elif settings.pool == "full_difficulty_filter":
                self.assertEqual(stages, ["grpo", "sample", "grpo", "predict"])
                grpo1, sample_s, grpo2, val_pred = [self.flags(i) for i in range(4)]
                self.assertEqual(grpo1[grpo1.index("--stage-steps") + 1], "112")
                self.assertEqual(grpo2[grpo2.index("--stage-steps") + 1], "336")
                pool1 = json.loads(Path(grpo1[grpo1.index("--pool") + 1]).read_text())
                self.assertEqual(len(pool1), 1798)
                self.assertTrue(self.held <= set(pool1))
                self.assertFalse(set(recipes.SPLIT_EXAMPLES["ids"]) & set(pool1))
                self.assertEqual(record["settings"]["steps"], 448)
                self.assertEqual(record["stage_steps"], [112, 336])
                self.assertEqual(val_pred[4:8], ["--prompt", "split_examples", "--max-new-tokens", "128"])
                self.assertTrue(Path(record["error_traces"]).is_file())
            elif settings.pool == "self_difficulty_filter":
                self.assertEqual(stages, ["grpo", "sample", "grpo"] + ["predict"] * 5)
                grpo1, sample_s, grpo2 = self.flags(0), self.flags(1), self.flags(2)
                self.assertEqual(grpo1[grpo1.index("--stage-steps") + 1], "93")
                self.assertEqual(grpo2[grpo2.index("--stage-steps") + 1], "281")
                pool1 = json.loads(Path(grpo1[grpo1.index("--pool") + 1]).read_text())
                self.assertEqual(len(pool1), 1498)
                self.assertFalse(self.held & set(pool1))
                self.assertFalse(set(recipes.SPLIT_EXAMPLES["ids"]) & set(pool1))
                self.assertEqual(self.stages[1][2], self.stages[0][1] / "step-0093")
                self.assertEqual(self.stages[2][2], self.stages[0][1] / "step-0093")
                self.assertEqual(record["settings"]["steps"], 374)
                self.assertEqual(record["stage_steps"], [93, 281])
                self.assertEqual(record["selected_checkpoint"]["stage"], "grpo-stage2")
                self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0281")
                self.assertTrue(Path(record["error_traces"]).is_file())
            elif settings.pool != "all":
                self.assertEqual(stages, ["grpo", "predict", "predict", "predict"])
                grpo = self.flags(0)
                self.assertIn("--pool", grpo)
                self.assertEqual([self.flags(i)[3] for i in (1, 2, 3)], ["holdout", "holdout", "validation"])
                for i in (1, 2, 3):
                    self.assertEqual(self.flags(i)[4:8], ["--prompt", settings.prompt, "--max-new-tokens", "128"])
                self.assertEqual(record["selected_checkpoint"]["checkpoint"], "step-0050")
                self.assertEqual(self.stages[3][2], self.root / "checkpoints" / record["run_id"] / "adapter")
                for name in ("adapter_model.safetensors", "tokenizer_config.json"):
                    self.assertTrue((self.stages[3][2] / name).is_file())
                pool = json.loads(Path(grpo[grpo.index("--pool") + 1]).read_text())
                expected_pool = 1498 if settings.prompt == "split_examples" else 1500
                self.assertEqual(len(pool), expected_pool)
                self.assertIn(EXAMPLE, pool)  # Only the worked_example prompt shows train_0000.
                self.assertEqual(record["settings"]["steps"], 100 if task == "T20" else 2 * 187)
                holdout = json.loads((self.root / "configs" / record["run_id"] / "holdout.json").read_text())
                self.assertEqual(set(holdout["ids"]), self.held)
                self.assertEqual(record["stages"][0]["mixed_reward_fraction"], 0.25)
                self.assertTrue(Path(record["error_traces"]).is_file())
            else:
                self.assertEqual(stages, ["grpo","predict"])
                self.assertIsNone(self.stages[0][2])
                # Original-style tasks keep their exact worker flags; only T27 changes the decoder length.
                self.assertEqual(self.flags(0)[::2], ["--task", "--seed", "--output", "--logs"])
                expected = ["--output", "--split", "--prompt", "--adapter"]
                if task == "T27":
                    expected[3:3] = ["--max-new-tokens"]
                    self.assertEqual(self.flags(1)[7], "128")
                self.assertEqual(self.flags(1)[::2], expected)
            self.assertEqual(workflow.audit_predictions(KIT, "validation", Path(record["predictions"]))["all"]["rows"],300)
        sft = self.task("C","Q02",source_id=completed["T03"]["run_id"])
        self.assertIn("-Q02-fromT03", sft["run_id"])
        self.assertEqual([s[0] for s in self.stages],["predict"])
        self.assertEqual(self.stages[0][2].name,"sft-adapter")
        again = self.task("C","T03",source_id=completed["T03"]["run_id"])
        self.assertEqual(again["sft_run"],completed["T03"]["run_id"])
        self.assertIn("-T03-fromT03",again["run_id"])
        self.assertEqual([s[0] for s in self.stages],["predict","grpo","predict"])
        compare = self.task("F","T18",source_id=completed["T18"]["run_id"],control_ids=[completed["T00"]["run_id"]])
        self.assertIn("-T18-fromT18",compare["run_id"])
        self.assertEqual([s[0] for s in self.stages],["predict","predict"])
        for selected in ("T04", "T18", "T21"):
            source = completed[selected]
            record = self.task("F","Q01",source_id=source["run_id"])
            self.assertIn(f"-Q01-from{selected}",record["run_id"])
            self.assertEqual(Path(record["predictions"]).name, record["run_id"]+"_submission.csv")
            self.assertEqual([s[0] for s in self.stages], ["predict"] * 3)
            self.assertEqual([self.flags(i)[3] for i in range(3)], ["validation", "validation", "test"])
            export = self.flags(2)
            self.assertEqual(export[5], source["prompt"])
            self.assertEqual("--max-new-tokens" in export, selected == "T21")
            self.assertNotIn("--dtype", export)
            self.assertIn(source["run_id"], Path(self.stages[2][3][3]).parts)
            self.assertEqual(record["greedy_max_new_tokens"], source["greedy_max_new_tokens"])
            self.assertEqual(record["dtype_check"]["reference"], "bf16")
            self.assertEqual(workflow.audit_predictions(KIT, "test", Path(record["predictions"]))["rows"],600)
        for action in (lambda:self.task("F","Q01"),lambda:self.task("F","Q01",source_id=sft["run_id"]),
                       lambda:self.task("B","T04",source_id=completed["T01"]["run_id"]),
                       lambda:self.task("E","T11",control_ids=[completed["T00"]["run_id"]]),
                       lambda:self.task("G","T22"), lambda:self.task("C","Q06"),
                       lambda:self.task("C","T25",source_id=completed["T21"]["run_id"]),
                       lambda:self.task("G","T21",change="steps600",parameters={"steps": 600}),
                       lambda:self.task("A","T00",parameters={"lr": 1e-4}),
                       lambda:self.task("G","Q04",change="passrates-byid",parameters={"prompt": "by_id"}),
                       lambda:self.task("G","Q05",change="prompt-lr",parameters={"lr": 1e-4}),
                       lambda:self.task("G","T21",expected_parent="T00"),
                       lambda:self.task("D","T26",control_ids=[completed["T00"]["run_id"]])):
            with self.assertRaises(ValueError):
                action()

    def test_research_main_line(self):
        frozen = self.task("A", "Q00")
        failures = self.task("G", "Q03", control_ids=[frozen["run_id"]])
        self.assertIn("-Q03-fromQ00", failures["run_id"])
        self.assertEqual(self.flags(0)[4:], ["--prompt", "starter", "--max-new-tokens", "128"])
        self.assertEqual(failures["failures"]["all"]["rows"], 300)
        val = self.root / "evaluations" / "validation" / failures["run_id"]
        self.assertTrue((val / "failures-by-template.csv").is_file())
        effect = json.loads((val / "controls" / frozen["run_id"] / "decoding-effect.json").read_text())
        self.assertEqual(effect["mcnemar_p_value"], 1.0)

        self.correct = lambda flags: flags["--prompt"] == "worked_example"
        prompts = self.task("G", "Q05")
        self.assertEqual(len(self.stages), 2 * len(recipes.Q05_PROMPTS))
        self.assertEqual(prompts["best_template"], "worked_example")
        self.assertEqual(prompts["prompt"], "worked_example")
        val = self.root / "evaluations" / "validation" / prompts["run_id"]
        self.assertEqual((val / "predictions.csv").read_text(),
                         (val / "templates" / "worked_example" / "predictions.csv").read_text())
        self.assertTrue((val / "predictions.errors.json").is_file())
        self.assertEqual(json.loads((val / "predictions.errors.json").read_text())["errors"], 0)

        samples = self.task("G", "Q04", expected_parent="Q00", change="passrates-worked",
                            parameters={"prompt": "worked_example"})
        self.assertEqual([s[0] for s in self.stages], ["sample"])
        self.assertTrue(samples["run_id"].endswith("-Q04-fromQ00-passrates-worked"))
        self.assertEqual(samples["prompt"], "worked_example")
        self.assertIsNone(samples["predictions"])
        rates = workflow.read_rows(Path(samples["pass_rates"]))
        self.assertEqual(len(rates), 1800)
        self.assertEqual(samples["pass_at_k"]["all"]["pass@16"], 2 / 3)
        starter_samples = self.task("G", "Q04")

        self.correct = self.final_checkpoint
        params = {"lr": 1e-4, "prompt": "worked_example"}
        main = self.task("G", "T21", expected_parent="T20", change="lr1em4-worked",
                         parameters={**params, "passes": 1})
        self.assertTrue(main["run_id"].endswith("-T21-fromT20-lr1em4-worked"))
        self.assertEqual((main["settings"]["lr"], main["settings"]["passes"], main["prompt"]),
                         (1e-4, 1, "worked_example"))
        grpo = self.flags(0)
        self.assertEqual(json.loads(grpo[grpo.index("--parameters") + 1]), {**params, "passes": 1})
        self.assertEqual(main["parameter_overrides"], {**params, "passes": 1})
        # The worked example's own question leaves the training pool; 1,499 // 8 keeps 187 updates per pass.
        pool = json.loads(Path(grpo[grpo.index("--pool") + 1]).read_text())
        self.assertEqual(len(pool), 1499)
        self.assertNotIn(EXAMPLE, pool)
        self.assertEqual(main["settings"]["steps"], 187)
        self.assertTrue((self.root / "checkpoints" / main["run_id"] / "adapter" / "tokenizer_config.json").is_file())

        with self.assertRaises(ValueError):  # The Q04 samples used a different prompt.
            self.task("G", "T22", source_id=starter_samples["run_id"], change="filter-lr1em4", parameters=params)
        staged = self.task("G", "T22", source_id=samples["run_id"], expected_parent="T21",
                           change="filter-lr1em4", parameters=params)
        self.assertIn("-T22-fromT21-filter-lr1em4", staged["run_id"])
        self.assertEqual([s[0] for s in self.stages], ["grpo", "sample", "grpo"] + ["predict"] * 5)
        first, second = self.stages[0], self.stages[2]
        self.assertIsNone(first[2])
        # Both stages together run T21's 2 x 187 updates, split 25% warm-up / 75% focused.
        self.assertEqual((staged["settings"]["steps"], staged["stage_steps"]), (374, [93, 281]))
        for index, expected_step in ((0, "93"), (2, "281")):
            flags = self.flags(index)
            self.assertEqual(flags[flags.index("--stage-steps") + 1], expected_step)
            self.assertNotIn(EXAMPLE, json.loads(Path(flags[flags.index("--pool") + 1]).read_text()))
        self.assertEqual(self.stages[1][2], first[1] / "step-0093")
        self.assertEqual(second[2], first[1] / "step-0093")
        sample_flags = self.flags(1)
        self.assertEqual(sample_flags[sample_flags.index("--samples") + 1], "8")
        self.assertNotIn(EXAMPLE, json.loads(Path(sample_flags[sample_flags.index("--pool") + 1]).read_text()))
        self.assertEqual([s["stage"] for s in staged["stages"]], ["grpo-stage1", "grpo-stage2"])
        for stage, planned in zip(staged["stages"], (93, 281)):
            self.assertEqual((stage["planned_steps"], stage["steps"]), (planned, planned))
            pool = stage["pool"]
            self.assertEqual(pool["questions"], 1499)
            self.assertEqual(pool["pool"], pool["mastered_kept"] + pool["mixed"] + pool["pass_rate_0_kept"])
            self.assertEqual(pool["mastered_kept"], round(0.12 * pool["mastered"]))
            self.assertEqual(pool["pass_rate_0_kept"], pool["pass_rate_0"])
            self.assertEqual(stage["mixed_reward_fraction"], 0.25)
        # Equal holdout scores: the later checkpoint wins.
        self.assertEqual((staged["selected_checkpoint"]["stage"], staged["selected_checkpoint"]["checkpoint"]),
                         ("grpo-stage2", "step-0281"))
        short = self.task("G", "T22", source_id=samples["run_id"], change="filter-pass1",
                          parameters={**params, "passes": 1})
        self.assertEqual((short["settings"]["steps"], short["stage_steps"]), (187, [46, 141]))

        self.correct = lambda flags: False
        warm = self.task("C", "T25", source_id=samples["run_id"], expected_parent="T21",
                         change="rft-lr1em4", parameters=params, control_ids=[main["run_id"]])
        self.assertIn("-T25-fromT21-rft-lr1em4", warm["run_id"])
        self.assertEqual([s[0] for s in self.stages], ["sft", "predict", "predict", "grpo"] + ["predict"] * 3)
        sft_flags = self.flags(0)
        self.assertIn("--sft-data", sft_flags)
        self.assertEqual(self.stages[1][2], self.stages[0][1])
        self.assertEqual([self.flags(i)[3] for i in (1, 2)], ["validation", "holdout"])
        self.assertEqual(self.stages[3][2], self.stages[0][1])
        self.assertIn("-Q06-fromT25-rft-lr1em4", warm["sft_evaluation_run"])
        data = Path(sft_flags[sft_flags.index("--sft-data") + 1])
        examples = [json.loads(x) for x in data.read_text().splitlines()]
        # The simulated Q04 solves two of three questions; each keeps its two shortest finished completions.
        # Under worked_example the example's own question (solved in the simulation) is left out.
        self.assertEqual(len(examples), 2 * sum(1 for r in TRAIN if r["id"] not in self.held | {EXAMPLE}
                                                and int(r["id"].split("_")[1]) % 3 != 2))
        self.assertNotIn(EXAMPLE, {x["id"] for x in examples})
        self.assertTrue(all(x["tokens"] in (10, 11, 12) for x in examples))
        self.assertEqual(warm["rft_data"]["examples"], len(examples))
        self.assertTrue((self.root / "evaluations" / "validation" / warm["run_id"] / "compared-to-Q06.json").is_file())
        self.assertEqual(warm["sft_settings"]["lr"], 2.5e-5)

        rescore = self.task("C", "Q06", source_id=warm["run_id"], expected_parent="T25")
        self.assertIn("-Q06-fromT25", rescore["run_id"])
        self.assertEqual([s[0] for s in self.stages], ["predict", "predict"])
        self.assertEqual(rescore["greedy_max_new_tokens"], 128)
        self.assertEqual(self.flags(0)[4:8], ["--prompt", "worked_example", "--max-new-tokens", "128"])
        resumed = self.task("C", "T25", source_id=warm["run_id"], expected_parent="T25",
                            change="rft-resume", parameters=params)
        self.assertIn("-T25-fromT25-", resumed["run_id"])
        self.assertEqual(resumed["sft_run"], warm["run_id"])
        self.assertEqual([s[0] for s in self.stages], ["predict", "predict", "grpo"] + ["predict"] * 3)
        # Launch T33, T34, T38 and T37 with their actual notebook CHANGE strings to verify run-name allocation and routing.
        self.correct = self.final_checkpoint
        for nb_name in ("G_research-main-line-T33-fromT21.ipynb", "G_research-main-line-T34-fromT33.ipynb",
                        "G_research-main-line-T38-fromT33.ipynb"):
            cfg = "".join(json.loads((ARCHIVE / nb_name).read_text())["cells"][1]["source"])
            vals = {}
            exec(cfg, {}, vals)
            rec = self.task(vals["GROUP"], vals["TASK"], expected_parent=vals["PARENT_TASK"],
                            seed=vals["SEED"], change=vals["CHANGE"], parameters=vals["PARAMETERS"])
            self.assertIn(f"-{vals['TASK']}-from{vals['PARENT_TASK']}-{vals['CHANGE']}", rec["run_id"])
            self.assertTrue(Path(rec["error_traces"]).is_file())
        one_step_samples = self.task("G", "Q04", expected_parent="Q00", change="passrates-onestep",
                                     parameters={"prompt": "one_step_per_line"})
        t37_cfg = "".join(json.loads((ARCHIVE / "outdate/C/C_sft-grpo-T37-fromT25.ipynb").read_text())["cells"][1]["source"])
        t37_vals = {}
        exec(t37_cfg, {}, t37_vals)
        t37_rec = self.task(t37_vals["GROUP"], t37_vals["TASK"], expected_parent=t37_vals["PARENT_TASK"],
                            seed=t37_vals["SEED"], source_id=one_step_samples["run_id"],
                            change=t37_vals["CHANGE"], parameters=t37_vals["PARAMETERS"])
        self.assertIn("-T37-fromT25-balanced-rft", t37_rec["run_id"])
        self.assertIn("-Q06-fromT37-balanced-rft", t37_rec["sft_evaluation_run"])
        self.assertTrue(t37_rec["rft_data"]["balance_templates"])
        t37_counts = [v["examples"] for v in t37_rec["rft_data"]["templates"].values()]
        self.assertEqual(len(set(t37_counts)), 1)
        self.assertTrue(Path(t37_rec["error_traces"]).is_file())
        with self.assertRaises(ValueError):  # A saved SFT stage keeps its prompt.
            self.task("C", "T25", source_id=warm["run_id"], change="rft-starter",
                      parameters={"prompt": "starter"})
        with self.assertRaises(ValueError):  # A saved SFT stage keeps its adapter shape.
            self.task("C", "T25", source_id=warm["run_id"], change="rft-rank2",
                      parameters={**params, "rank": 2})

    def dtype(self, index):
        flags = self.flags(index)
        return flags[flags.index("--dtype") + 1] if "--dtype" in flags else None

    def test_export_dtype_rule(self):
        trained = self.task("A", "T00")
        self.correct = lambda flags: flags.get("--dtype") != "fp16"
        bf16 = self.task("F", "Q01", source_id=trained["run_id"])
        self.assertEqual([self.dtype(i) for i in range(3)], ["bf16", "fp16", None])
        self.assertTrue(bf16["dtype_check"]["fp16_degrades"])
        self.assertEqual(bf16["dtype_check"]["inference_dtype_without_bf16"], "fp32")
        self.assertEqual(bf16["dtype_check"]["fp16_versus_reference"]["newly_missed"],
                         sum(int(r["answer"]) != 0 for r in VALIDATION))
        self.bf16 = False
        degraded = self.task("F", "Q01", source_id=trained["run_id"])
        self.assertEqual(degraded["dtype_check"]["reference"], "fp32")
        self.assertEqual([self.dtype(i) for i in range(3)], ["fp32", "fp16", "fp32"])
        self.assertEqual(degraded["export_dtype"], "fp32")
        self.correct = lambda flags: True
        stable = self.task("F", "Q01", source_id=trained["run_id"])
        self.assertFalse(stable["dtype_check"]["fp16_degrades"])
        self.assertEqual((stable["inference_dtype_without_bf16"], stable["export_dtype"]), ("fp16", "auto"))
        self.assertIsNone(self.dtype(2))

    def test_old_worker_snapshot(self):
        current = workflow.predict_options(ARCHIVE / "tools" / "group_model.py")
        self.assertEqual(current["--dtype"], ("auto", "bf16", "fp16", "fp32"))
        self.assertIn("holdout", current["--split"])
        self.assertIn("--max-new-tokens", current)
        self.assertIsNone(current["--prompt"])  # Imported from group_recipes; every current template.
        plain = {"--split": "test", "--prompt": "starter", "--adapter": None}
        configs = ARCHIVE.parent / "result" / "configs"
        for script in configs.glob("*/group_model.py"):
            self.assertTrue(workflow.supports(script, plain), script)
        # The original T03 worker predates dtype and holdout support. Later snapshots can support both.
        legacy = configs / "12-03-20-31_C_sft-grpo-T03-fromT00-sft1-grpo150" / "group_model.py"
        trained = self.task("C", "T03")
        snapshot = self.root / "configs" / trained["run_id"]
        script = snapshot / "group_model.py"
        script.write_text(legacy.read_text() if legacy.is_file() else OLD_WORKER)
        self.assertFalse(workflow.supports(script, {**plain, "--dtype": "bf16"}))
        self.assertFalse(workflow.supports(script, {**plain, "--split": "holdout"}))
        self.assertNotIn("--dtype", workflow.predict_options(snapshot / "group_model.py"))
        export = self.task("F", "Q01", source_id=trained["run_id"], expected_parent="T03")
        # The dtype checks need --dtype, so they use the export run's own worker; the plain export keeps the
        # source run's worker.
        workers = [Path(self.stages[i][3][3]).parent.name for i in range(3)]
        self.assertEqual(workers, [export["run_id"], export["run_id"], trained["run_id"]])
        self.assertEqual(list(export["predict_scripts"]), [
            str(Path(self.stages[i][1]).relative_to(self.root)) for i in range(3)])
        self.assertEqual([Path(p).parent.name for p in export["predict_scripts"].values()], workers)
        self.assertEqual(Path(export["predictions"]).name, export["run_id"] + "_submission.csv")
        self.assertEqual(workflow.predict_options(snapshot / "group_model.py")["--prompt"],
                         ["starter", "without_example"])

if __name__ == "__main__":
    unittest.main()
