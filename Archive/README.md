# Running the notebooks

[Project overview](../README.md) · [Notebook index](checklist.md#group-notebooks-and-direct-predecessors) · [Training notes](improvement.md) · [Results](../result/README.md)

## Colab

1. Mount Google Drive at `/content/drive`. Create `MyDrive/DL_Project2` and keep the repository’s `Archive/` and `result/` paths under it. Restore the [four course CSVs](data_analysis.md) in `Archive/project2_starterkit/` from the student distribution.
2. Open the notebook for the desired run. Each launcher checks its helper files by SHA-256. For manual setup, copy the files listed in `TOOL_HASHES` from [pinned](pinned/) under the notebook’s `TOOLS_REVISION` into `MyDrive/DL_Project2/Archive/tools/<TOOLS_REVISION>/`. The setup cells install the recorded dependencies.
3. For prediction only, use the [inference instructions](../result/README.md#final-release). For training, check the inputs below before running all cells. An empty `CONTROL_RUN_IDS` list skips optional comparisons with earlier runs.

## Research main line

| Notebook | Training inputs | Submitted settings |
|---|---|---|
| [T129](E_training-curriculum-T129-fromT121.ipynb) | [T121](outdate/C/C_sft-grpo-T121-fromT115.ipynb) supervised adapter and its run record. Set `SOURCE_RUN` to the matching run ID. | L4, seed 42, `subtract-focus`, 200 GRPO updates |
| [T131](C_sft-grpo-T131-fromT00.ipynb) | Frozen Qwen base and the supplied training set. Leave `SOURCE_RUN` empty. | A100, seed 42, `script-traces`, two supervised epochs and 240 GRPO updates |

Both runs use 16 draws per training prompt. Validation and test exports use the same fixed `one_step_per_line` prompt, greedy decoding and the course parser. The [starter baseline](A_baseline-optimization-T00-fromT00.ipynb) provides the reference comparison.

## Notebook names, variants and rotation

A `T` ID identifies training. A `Q` ID identifies an evaluation or export. In `<group>_<method>-<task>-from<parent>[-<feature>].ipynb`, the parent identifies the immediate predecessor. A root repeats its own ID. The [index](checklist.md#group-notebooks-and-direct-predecessors) links current and [archived notebooks](outdate/README.md). Small parameter variations share a task ID and differ in the run suffix.

## Reproduce T44 uniform SFT validation

To audit the historical T44 comparison from saved responses, run `python Archive/tools/reproduce_t44_sft.py audit` from the repository root. The [L4 replay](../result/evaluations/validation/12-04-15-12_C_sft-grpo-T44-fromT40-uniform/sft-l4/replay.json) records the hardware-specific result.
