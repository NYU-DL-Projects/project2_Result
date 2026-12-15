# Teaching a small language model arithmetic

**Jingyu He and Hongda Wu** · NYU Deep Learning · Fall 2026 · Project 2

[Report](project2_report.pdf) · [Run guide](Archive/README.md) · [Results](result/README.md) · [Notebook index](Archive/checklist.md#group-notebooks-and-direct-predecessors) · [Assignment](project2.pdf) · [GitHub](https://github.com/NYU-DL-Projects/project2_Result.git)

We adapted `Qwen2.5-0.5B-Instruct` to solve some integer arithmetic problems with **964,608 trainable LoRA parameters**. On 300 validation questions, the frozen model solved 139, the starter GRPO model solved 142, and both final models solved **298**.

## Final submissions

| Model · seed 42 | SFT | GRPO | Public | Private | Files |
|---|---:|---:|---:|---:|---|
| [T129 · step 200](Archive/E_training-curriculum-T129-fromT121.ipynb) | 297/300 | 298/300 | 180/180 | 417/420 | [Adapter](result/checkpoints/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus/adapter/) · [Checksums](result/manifests/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus_winning-adapter.json) · [CSV](result/evaluations/test/12-09-21-25_F_prompt-generation-Q01-fromT129-greedy-test/12-09-21-25_F_prompt-generation-Q01-fromT129-greedy-test_submission.csv) · [Inference](result/configs/12-09-20-52_E_training-curriculum-T129-fromT121-subtract-focus/group_model.py) |
| [T131 · step 240](Archive/C_sft-grpo-T131-fromT00.ipynb) | 298/300 | 298/300 | 179/180 | **418/420** | [Adapter](result/checkpoints/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces/adapter/) · [Checksums](result/manifests/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces_winning-adapter.json) · [CSV](result/evaluations/test/12-12-00-54_F_prompt-generation-Q01-fromT131-greedy-test/12-12-00-54_F_prompt-generation-Q01-fromT131-greedy-test_submission.csv) · [Inference](result/configs/12-11-23-57_C_sft-grpo-T131-fromT00-script-traces/group_model.py) |

**T131 earned the team’s best private score of 0.99523.** Both submissions answered 597 of 600 test questions correctly. They disagreed on six answers.

- **T129** started from [T121’s supervised adapter](result/checkpoints/12-09-03-23_C_sft-grpo-T121-fromT115-recollected/sft-adapter/). Six of the eight questions in each GRPO update involved multiplication followed by subtraction. The reward used final-answer correctness.
- **T131** learned from worked solutions for the 1,800 supplied training questions. GRPO rewarded the correct answer and consecutive matching steps from the start of the solution.

## Reproducing the results

See the [Colab instructions](Archive/README.md#colab) and [recorded commands](result/README.md#final-release). Both exports use one greedy completion per expression, a fixed prompt and a 128-token limit. The [experiment register](Archive/checklist.md) and [training notes](Archive/improvement.md) document the comparisons.
