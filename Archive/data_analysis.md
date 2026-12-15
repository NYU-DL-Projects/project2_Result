# Project 2 data inventory

Checked the four supplied CSVs on December 3, 2026. Use `project2_data/` for local runs. The starter kit contains a byte-identical copy of each file for its self-contained Colab workflow. [SHA-256 inventory](../result/manifests/starter-inventory.json) · [Assignment, pp. 1–2](../project2.pdf)

| File | Rows | Easy | Medium | Hard | Columns |
|---|---:|---:|---:|---:|---|
| `train.csv` | 1,800 | 600 | 600 | 600 | `id,expression,difficulty,answer` |
| `validation.csv` | 300 | 100 | 100 | 100 | `id,expression,difficulty,answer` |
| `test.csv` | 600 | 200 | 200 | 200 | `id,expression,difficulty` |
| `sample_submission.csv` | 600 | — | — | — | `id,answer` |

Each CSV has unique IDs and no empty fields. Training, validation and test IDs are disjoint. Each split also has unique expression strings, with zero exact string matches across splits. All supplied training and validation answers parse as integers. The sample has the same IDs in the same order as the test set. Every sample answer is the starter’s invalid sentinel, `-999999`.

## How to use the splits

Use the supplied training expressions and labels for GRPO rewards and any optional SFT warm start. Use the validation labels to compare methods. Report overall exact-match accuracy out of 300 and easy, medium and hard accuracy out of 100 each. Invalid generations count as incorrect. The saved traces let the team distinguish a formatting failure from a well-formed wrong answer.

The test set contains expressions and difficulty tags. Only the expression goes into the fixed inference prompt. Export the parser’s integer from the model’s single greedy completion. The test labels are held by Kaggle, which reports public and private accuracy on 30% and 70% of this split.
