"""Verify T45 expanded partial-product corpus provenance, strict equation checks, and recipe bounds."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parent
KIT = ARCHIVE / "project2_starterkit"
sys.path.insert(0, str(ARCHIVE / "tools"))

import group_recipes as recipes
import partial_product_traces as ppt


class T45ExpandedPartials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (KIT / "train.csv").open(newline="") as stream:
            cls.train_rows = list(csv.DictReader(stream))
        cls.manifest_path = REPO / "result/manifests" / ppt.T45_CORPUS_FILENAME

    def test_manifest_rebuilds_byte_identically_from_archived_runs(self):
        rebuilt = ppt.build_expanded_partials(REPO / "result", self.train_rows, seed=42)
        payload = "".join(json.dumps(item, ensure_ascii=True) + "\n" for item in rebuilt).encode()
        self.assertEqual(sha256(payload).hexdigest(), ppt.T45_CORPUS_SHA256)
        self.assertTrue(self.manifest_path.is_file())
        self.assertEqual(self.manifest_path.read_bytes(), payload)

    def test_manifest_passes_strict_verification_and_holdout_isolation(self):
        examples, summary = ppt.load_and_verify_expanded_partials(
            self.manifest_path, self.train_rows, expected_sha256=ppt.T45_CORPUS_SHA256
        )
        self.assertEqual(summary["examples"], 1474)
        self.assertEqual(summary["by_template"], {
            "DD + DD": 250,
            "DD - DD": 250,
            "DD * D": 250,
            "DD + D * D": 250,
            "(DD - DD) * D": 250,
            "DD * DD - DD": 224,
        })
        held = set(recipes.holdout_ids(self.train_rows))
        ids = {item["id"] for item in examples}
        self.assertEqual(len(ids), 1474)
        self.assertFalse(ids & held)

    def test_t45_recipe_budget_and_notebook_alignment(self):
        settings = recipes.recipe("T45")
        self.assertEqual(settings.trainable_count, 964_608)
        self.assertLessEqual(settings.trainable_count, 1_000_000)
        self.assertEqual((settings.rank, settings.mlp_rank, settings.alpha), (1, 2, 32))
        self.assertEqual((settings.group_size, settings.prompts_per_step, settings.prompt), (16, 8, "one_step_per_line"))
        fitted = recipes.fit_to_pool(settings, 1500)
        self.assertEqual(fitted.steps, 374)
        self.assertEqual(recipes.SFT_SETTINGS["T45"]["updates"], 185)
        nb = json.loads((ARCHIVE / "outdate/C/C_sft-grpo-T45-fromT40.ipynb").read_text())
        setup = "".join(nb["cells"][3]["source"])
        self.assertIn(ppt.T45_CORPUS_SHA256, setup)


if __name__ == "__main__":
    unittest.main()
