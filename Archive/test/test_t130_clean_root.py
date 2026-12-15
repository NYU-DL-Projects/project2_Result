"""Tests for T130: T129's recipe at the end of its lineage rebuilt from T36 without reading Q11's archive."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
RESULT = ARCHIVE.parent / "result"
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import clean_lineage
import fill_in
import group_recipes as recipes
import group_workflow as workflow

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T121 = "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"


def record(root, run_id, task, source, **extra):
    folder = root / "configs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    workflow.write_json(folder / "run.json", {"schema": 1, "run_id": run_id, "task": task, "source_run": source,
                                              "status": "complete", "kind": "training", **extra})
    return folder


class T130CleanRoot(unittest.TestCase):
    def test_recipe_is_t129s(self):
        self.assertEqual(recipes.recipe("T130"), recipes.recipe("T129"))
        for registry in (recipes.SFT_CONTINUATIONS, recipes.MULTIPLY_SUBTRACT_FOCUS_TASKS, recipes.SCHEDULED_GRPO_TASKS,
                         recipes.REFERENCE_REWARD_TASKS, recipes.SOURCE_REQUIRED, recipes.GROUPS["E"]):
            self.assertIn("T130", registry)
        self.assertEqual((recipes.SOURCES["T130"], recipes.PARENTS["T130"]), (("T121",), "T121"))
        self.assertEqual(recipes.controls_for("T130"), ("T121", "T129", "T130"))

    def test_chain_reruns_each_step_of_t129s_lineage_with_the_archived_step_as_control(self):
        tasks = [step[1] for step in workflow.CLEAN_ROOT_CHAIN]
        self.assertEqual(tasks, ["T60", "T61", "T115", "T121"])
        source = clean_lineage.T36_RUN
        for group, task, change, seed, control in workflow.CLEAN_ROOT_CHAIN:
            self.assertIn(task, recipes.GROUPS[group])
            self.assertEqual(seed == 43, change.endswith("seed43"))
            self.assertLessEqual(len(change.split("-")), 2)
            archived = json.loads((RESULT / "configs" / control / "run.json").read_text())
            self.assertEqual((archived["task"], archived["seed"]), (task, seed))
            self.assertIn(task, recipes.controls_for(task))
            self.assertEqual(archived["from_task"], recipes.PARENTS.get(task, archived["from_task"]))
        self.assertEqual(workflow.CLEAN_ROOT_CHAIN[0][2], clean_lineage.FRESH_PARTIALS)
        # T129's own lineage: T121 <- T115 seed 43 <- T61 <- T60 <- T36.
        chain, run = [], T121
        for _ in range(4):
            chain.append(run)
            run = json.loads((RESULT / "configs" / run / "run.json").read_text())["source_run"]
        self.assertEqual(chain[::-1], [step[4] for step in workflow.CLEAN_ROOT_CHAIN])
        self.assertEqual(run, source)

    def test_fresh_partials_read_t36_rollouts_only(self):
        rows = workflow.read_rows(KIT / "train.csv")
        selection, _ = workflow.trace_sft_examples(rows, clean_lineage.t36_groups(RESULT), "uniform", 42,
                                                   arithmetic=False)
        hard = clean_lineage.hard_rows(rows, selection)
        with TemporaryDirectory() as temp:  # No Q11 archive at all: the fresh replay must not need it.
            root = Path(temp)
            (root / "logs").mkdir()
            (root / "logs" / clean_lineage.T36_RUN).symlink_to(RESULT / "logs" / clean_lineage.T36_RUN)
            fresh, draws = clean_lineage.replay_partials(root, hard, q11=False)
            with self.assertRaises(FileNotFoundError):
                clean_lineage.replay_partials(root, hard)
        self.assertEqual((len(hard), draws), (68, 0))
        self.assertEqual(fresh, {})  # T36 never wrote a partial product itself, so all 68 are collected anew.

    def test_t121_reads_a_rebuilt_t61_corpus_checked_against_its_own_record(self):
        corpus = (RESULT / "configs" / T61 / "sft-examples.jsonl").read_bytes()
        self.assertTrue(fill_in.is_t61_corpus(RESULT / "configs" / T61 / "sft-examples.jsonl"))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            from hashlib import sha256
            new = b"\n".join(corpus.split(b"\n")[1:])  # A different corpus, as a rebuilt T61 would write.
            folder = record(root, "t61-new", "T61", "t60-new", sft_corpus={"sha256": sha256(new).hexdigest()})
            (folder / "sft-examples.jsonl").write_bytes(new)
            record(root, "t115-new", "T115", "t61-new")
            record(root, "t121-new", "T121", "t115-new")
            self.assertEqual(fill_in.lineage_parent_corpus(root, "t115-new"), folder / "sft-examples.jsonl")
            self.assertEqual(len(fill_in.load_parent(folder / "sft-examples.jsonl")), 1776)
            (folder / "sft-examples.jsonl").write_bytes(new + b"\n")  # Not the corpus the run recorded.
            self.assertFalse(fill_in.is_t61_corpus(folder / "sft-examples.jsonl"))
            with self.assertRaises(ValueError):
                fill_in.load_parent(folder / "sft-examples.jsonl")
            other = record(root, "t65", "T65", "t61-new", sft_corpus={"sha256": sha256(new).hexdigest()})
            (other / "sft-examples.jsonl").write_bytes(new)
            self.assertFalse(fill_in.is_t61_corpus(other / "sft-examples.jsonl"))  # Only a T61 run's corpus.
            (folder / "sft-examples.jsonl").write_bytes(corpus)  # The archived corpus under a rebuilt T61's name.
            self.assertFalse(fill_in.is_t61_corpus(folder / "sft-examples.jsonl"))

    def chain(self, root, t60=None, t121_sft=None, t115_seed=43):
        """Records of a rebuilt chain T60 -> T61 -> T115 -> T121 from T36; returns the T121 run ID."""
        source = clean_lineage.T36_RUN
        for i, (group, task, change, seed, _) in enumerate(workflow.CLEAN_ROOT_CHAIN):
            run_id = f"12-10-0{i}-00_{group}_x-{task}-fromX-{change}"
            extra = {}
            if task == "T60":
                extra["collection"] = t60 if t60 is not None else {"q11_archive_read": False}
            if task == "T115":
                seed = t115_seed
            if task == "T121":
                extra["sft_run"] = t121_sft or run_id
            record(root, run_id, task, source, change=change, seed=seed, started_at=f"2026-12-10T0{i}:00", **extra)
            for path in ("checkpoints/{}/adapter/adapter_model.safetensors", "checkpoints/{}/sft-adapter/adapter_model.safetensors",
                         "logs/{}/grpo/groups.jsonl"):
                (root / path.format(run_id)).parent.mkdir(parents=True, exist_ok=True)
                (root / path.format(run_id)).write_text("x")
            workflow.write_json(root / "logs" / run_id / "grpo/stats.json", {"gpu": "NVIDIA A100-SXM4-40GB"})
            source = run_id
        return source

    def test_t130_needs_the_exact_rebuilt_chain(self):
        self.assertIsNone(workflow.clean_root_lineage(RESULT, T121))  # T129's T121 descends from Q11's archive.
        for kwargs in ({}, {"t60": {"q11_draws": 3120}}, {"t121_sft": T121}, {"t115_seed": 42}):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}), TemporaryDirectory() as temp:
                root = Path(temp)
                end = self.chain(root, **kwargs)
                runs = workflow.clean_root_lineage(root, end)
                if kwargs:
                    self.assertIsNone(runs)  # Q11 read, another T121's SFT, or the wrong T115 seed.
                else:
                    self.assertEqual(list(runs), ["T121", "T115", "T61", "T60"])

    def test_completed_run_resumes_only_usable_a100_or_l4_runs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            end = self.chain(root)
            t61 = workflow.clean_root_lineage(root, end)["T61"]
            t60 = workflow.clean_root_lineage(root, end)["T60"]
            self.assertEqual(workflow.completed_run(root, "T61", t60, "fresh-root", 42), t61)
            workflow.write_json(root / "logs" / t61 / "grpo/stats.json", {"gpu": "NVIDIA L4"})
            self.assertEqual(workflow.completed_run(root, "T61", t60, "fresh-root", 42), t61)  # L4 allowed too.
            workflow.write_json(root / "logs" / t61 / "grpo/stats.json", {"gpu": "Tesla T4"})
            self.assertIsNone(workflow.completed_run(root, "T61", t60, "fresh-root", 42))  # A100 or L4 only.
            workflow.write_json(root / "logs" / t61 / "grpo/stats.json", {"gpu": "NVIDIA A100-SXM4-40GB"})
            (root / "logs" / t61 / "grpo/groups.jsonl").unlink()
            self.assertIsNone(workflow.completed_run(root, "T61", t60, "fresh-root", 42))  # T115 reads this log.
            self.assertIsNone(workflow.completed_run(root, "T61", "t60-other", "fresh-root", 42))

    @staticmethod
    def archived_inputs(root):
        """The archived inputs the chain's preflight looks for on Drive."""
        import clean_trace_filter as ctf
        clean_lineage.t36_groups(root).parent.mkdir(parents=True, exist_ok=True)
        clean_lineage.t36_groups(root).write_text("{}\n")
        for run in (ctf.T35_REF_RUN, ctf.T35_BIN_RUN):
            path = root / "evaluations/holdout" / run / "grpo/step-0025/predictions.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("{}\n")
        for *_, run in workflow.CLEAN_ROOT_CHAIN:
            (root / "evaluations/validation" / run).mkdir(parents=True)
            (root / "evaluations/validation" / run / "predictions.csv").write_text("id,answer\n")

    def test_chain_checks_its_archived_inputs_first(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(workflow, "drive_results", return_value=root), \
                 patch.object(workflow, "run_task", side_effect=AssertionError("no stage may start")), \
                 self.assertRaisesRegex(FileNotFoundError, "T130's chain needs these inputs") as caught:
                workflow.clean_root_chain(KIT)
            for name in ("groups.jsonl", "step-0325", "holdout predictions", "validation predictions"):
                self.assertIn(name, str(caught.exception))

    def test_chain_skips_completed_stages(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            end = self.chain(root)
            self.archived_inputs(root)
            with patch.object(workflow, "drive_results", return_value=root), \
                 patch.object(clean_lineage, "teacher", return_value=root), \
                 patch.object(workflow, "run_task", side_effect=AssertionError("no stage should rerun")), \
                 patch("sys.stdout"):
                runs = workflow.clean_root_chain(KIT)
            self.assertEqual(runs["T121"], end)

    def test_final_answer_filter_uses_the_starter_parser(self):
        import clean_trace_filter as ctf
        row = {"id": "train_x", "expression": "57 * 79 - 22", "answer": "4481"}
        trace = "57 * 70 = 3990\n57 * 9 = 513\n3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481"
        self.assertTrue(ctf.format_only_partial_products(row, trace))
        self.assertFalse(ctf.format_only_partial_products(row, trace.replace("FINAL: 4481", "FINAL: ４４８１")))


if __name__ == "__main__":
    unittest.main()
