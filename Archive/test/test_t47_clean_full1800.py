"""Verify T47 clean final-answer-only full-1,800 corpus provenance, compliance, and recipe bounds."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]  # The kit holds the starter parser.

import clean_trace_filter as ctf
import group_recipes as recipes


class T47CleanFull1800(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (KIT / "train.csv").open(newline="") as stream:
            cls.train_rows = list(csv.DictReader(stream))
        cls.manifest_path = REPO / "result/manifests" / ctf.T47_CORPUS_FILENAME

    def test_manifest_rebuilds_byte_identically_from_archived_runs(self):
        rebuilt = ctf.build_clean_full1800_partials(REPO / "result", self.train_rows, seed=42)
        payload = "".join(json.dumps(item, ensure_ascii=True) + "\n" for item in rebuilt).encode()
        self.assertEqual(sha256(payload).hexdigest(), ctf.T47_CORPUS_SHA256)
        self.assertTrue(self.manifest_path.is_file())
        self.assertEqual(self.manifest_path.read_bytes(), payload)

    def test_manifest_passes_final_answer_only_verification_on_train_only(self):
        examples, summary = ctf.load_and_verify_clean_corpus(
            self.manifest_path, self.train_rows, expected_sha256=ctf.T47_CORPUS_SHA256
        )
        self.assertEqual(summary["examples"], 1792)
        self.assertEqual(summary["filter_policy"], "final_answer_only_plus_surface_format")
        self.assertEqual(summary["by_template"], {
            "DD + DD": 300,
            "DD - DD": 300,
            "DD * D": 300,
            "DD + D * D": 300,
            "(DD - DD) * D": 300,
            "DD * DD - DD": 292,
        })
        train_ids = {row["id"] for row in self.train_rows}
        ids = {item["id"] for item in examples}
        self.assertEqual(len(ids), 1792)
        self.assertTrue(ids <= train_ids)

    def test_t47_recipe_budget_and_notebook_alignment(self):
        settings = recipes.recipe("T47")
        self.assertEqual(settings.trainable_count, 964_608)
        self.assertLessEqual(settings.trainable_count, 1_000_000)
        self.assertEqual((settings.rank, settings.mlp_rank, settings.alpha), (1, 2, 32))
        self.assertEqual((settings.group_size, settings.prompts_per_step, settings.prompt, settings.pool),
                         (16, 8, "one_step_per_line", "full_all"))
        fitted = recipes.fit_to_pool(settings, 1800)
        self.assertEqual(fitted.steps, 450)
        self.assertEqual(recipes.SFT_SETTINGS["T47"]["updates"], 224)
        nb = json.loads((ARCHIVE / "outdate/C/C_sft-grpo-T47-fromT45.ipynb").read_text())
        setup = "".join(nb["cells"][3]["source"])
        self.assertIn(ctf.T47_CORPUS_SHA256, setup)
        self.assertNotIn("partial_product_traces.py", setup)


if __name__ == "__main__":
    unittest.main()
