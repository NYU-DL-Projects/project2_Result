# Results and inference

[Report](../project2_report.pdf) · [Run guide](../Archive/README.md) · [Submission register](../Archive/checklist.md#submission-register)

## Final release

Both submitted runs used seed 42. The table links each model to its own training record and test export.

| Run | Training | Inference | Test output |
|---|---|---|---|
| T129 · L4 · step 200 | [Settings](configs/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus/run.json) · [Metrics](evaluations/validation/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus/predictions.metrics.json) | [Adapter](checkpoints/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus/adapter/) · [Script](configs/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus/group_model.py) · [Commands](configs/12-09-21-25_F_prompt-generation-Q01-fromT129-greedy-test/commands.jsonl) | [CSV](evaluations/test/12-09-21-25_F_prompt-generation-Q01-fromT129-greedy-test/12-09-21-25_F_prompt-generation-Q01-fromT129-greedy-test_submission.csv) · [Audit](evaluations/test/12-09-21-25_F_prompt-generation-Q01-fromT129-greedy-test/12-09-21-25_F_prompt-generation-Q01-fromT129-greedy-test_submission.metrics.json) |
| T131 · A100 · step 240 | [Settings](configs/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces/run.json) · [Metrics](evaluations/validation/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces/predictions.metrics.json) | [Adapter](checkpoints/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces/adapter/) · [Script](configs/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces/group_model.py) · [Commands](configs/12-12-00-54_F_prompt-generation-Q01-fromT131-greedy-test/commands.jsonl) | [CSV](evaluations/test/12-12-00-54_F_prompt-generation-Q01-fromT131-greedy-test/12-12-00-54_F_prompt-generation-Q01-fromT131-greedy-test_submission.csv) · [Audit](evaluations/test/12-12-00-54_F_prompt-generation-Q01-fromT131-greedy-test/12-12-00-54_F_prompt-generation-Q01-fromT131-greedy-test_submission.metrics.json) |

[T129 checksums](manifests/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus_winning-adapter.json) · [T131 checksums](manifests/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces_winning-adapter.json)

To rerun T129’s GRPO stage, use [T121’s supervised adapter](checkpoints/12-09-03-23_C_sft-grpo-T121-fromT115-recollected/sft-adapter/) as `--adapter` in the [recorded training command](configs/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus/commands.jsonl). Its [checksums](manifests/12-09-03-23_C_sft-grpo-T121-fromT115-recollected_sft-adapter.json) cover all ten files. T121 trained for one epoch on [1,799 examples](configs/12-09-03-23_C_sft-grpo-T121-fromT115-recollected/sft-examples.jsonl). T131 starts directly from the frozen base model.

### Reproduce a submission

After [Colab setup](../Archive/README.md#colab), install the [recorded dependencies](configs/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces/requirements.txt). Run this in a Colab shell cell with `%%bash`. For T129, replace `RUN` with `12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus`.

```bash
ROOT=/content/drive/MyDrive/DL_Project2
RUN=12-11-23-57_C_sft-grpo-T131-fromT00-script-traces
python "$ROOT/result/configs/$RUN/group_model.py" predict \
  --kit "$ROOT/Archive/project2_starterkit" \
  --adapter "$ROOT/result/checkpoints/$RUN/adapter" \
  --split test --prompt one_step_per_line --max-new-tokens 128 \
  --output "$ROOT/result/evaluations/test/replay/$RUN.csv"
```

Compare the output to the corresponding CSV above. Each file should contain 600 unique IDs in the order given by `sample_submission.csv`. The adjacent JSONL file stores the generated text for each prediction.

## Record-setting checkpoints

The [checkpoint folders](checkpoints/) contain adapter weights, configuration and tokenizer files. Match the complete run ID to [configs](configs/), [logs](logs/) and [validation results](evaluations/validation/). The [manifests](manifests/) record checksums for selected releases.
