# Greedy training-set comparison, T104 through T110

The highest fitting accuracy was 1473/1,484 (99.26%), from T109/protected. The best multiply–subtract count was 224/234, from T109/protected, T109/repair.

The full train.csv column joins the 1,500 fresh greedy predictions with 300 existing, disjoint development predictions from the same checkpoint (original evaluation batches of eight). It is a complete file-wide count and includes model-selection data. Each checkpoint answered the same 1,484 fitting questions and 16 separately reserved multiply–subtract questions from train.csv. The development split of 300 was excluded. Every greedy score used the same NVIDIA L4, bf16, Q21-check prompt, batch of 48 sorted by expression template and row ID, and a maximum of 128 new tokens. For the sampled column, eight earlier training-guided completions were scored on each of the same 16 reserved expressions.

| Checkpoint | Fitting questions, /1,484 | Multiply–subtract, /234 | Reserved multiply–subtract, /16 | Same 16, sampled finals /128 | Full train.csv, /1,800 |
|---|---:|---:|---:|---:|---:|
| [T104/ordinary](../../train/12-07-12-12_D_grpo-reward-sampling-T104-fromT103-subtraction-fork/ordinary/greedy-fitting/audit.json) | 1460 | 214 | 14 | 115 | 1766 |
| [T104/subtraction](../../train/12-07-12-12_D_grpo-reward-sampling-T104-fromT103-subtraction-fork/subtraction/greedy-fitting/audit.json) | 1462 | 216 | 16 | 121 | 1771 |
| [T105/control](../../train/12-07-12-50_D_grpo-reward-sampling-T105-fromT104-product-probe/control/greedy-fitting/audit.json) | 1436 | 201 | 13 | 104 | 1735 |
| [T105/product](../../train/12-07-12-50_D_grpo-reward-sampling-T105-fromT104-product-probe/product/greedy-fitting/audit.json) | 1442 | 203 | 13 | 113 | 1743 |
| [T106/diffuse](../../train/12-07-13-06_D_grpo-reward-sampling-T106-fromT104-confirmed-forks/diffuse/greedy-fitting/audit.json) | 1460 | 216 | 15 | 118 | 1768 |
| [T106/focused](../../train/12-07-13-06_D_grpo-reward-sampling-T106-fromT104-confirmed-forks/focused/greedy-fitting/audit.json) | 1458 | 213 | 15 | 117 | 1766 |
| [T107/diffuse](../../train/12-07-13-15_D_grpo-reward-sampling-T107-fromT106-greedy-decisions/diffuse/greedy-fitting/audit.json) | 1470 | 222 | 16 | 121 | 1781 |
| [T107/focused](../../train/12-07-13-15_D_grpo-reward-sampling-T107-fromT106-greedy-decisions/focused/greedy-fitting/audit.json) | 1466 | 218 | 16 | 120 | 1777 |
| [T108/decision](../../train/12-07-13-42_D_grpo-reward-sampling-T108-fromT106-challenger-digits/decision/greedy-fitting/audit.json) | 1468 | 220 | 16 | 122 | 1779 |
| [T108/suffix](../../train/12-07-13-42_D_grpo-reward-sampling-T108-fromT106-challenger-digits/suffix/greedy-fitting/audit.json) | 1470 | 222 | 16 | 121 | 1781 |
| [T109/protected](../../train/12-07-13-56_D_grpo-reward-sampling-T109-fromT107-protect-decisions/protected/greedy-fitting/audit.json) | 1473 | 224 | 16 | 122 | 1783 |
| [T109/repair](../../train/12-07-13-56_D_grpo-reward-sampling-T109-fromT107-protect-decisions/repair/greedy-fitting/audit.json) | 1472 | 224 | 16 | 122 | 1783 |
| [T110/equal](../../train/12-07-14-26_D_grpo-reward-sampling-T110-fromT106-repeat-margin/equal/greedy-fitting/audit.json) | 1470 | 222 | 16 | 121 | 1781 |
| [T110/weighted](../../train/12-07-14-26_D_grpo-reward-sampling-T110-fromT106-repeat-margin/weighted/greedy-fitting/audit.json) | 1467 | 221 | 16 | 121 | 1778 |

Comparing T109/protected with T104/subtraction on the same fitting pool gives 14 newly correct and 3 newly wrong answers. Across all 14 arms, 2 fitting questions were answered incorrectly every time. The first errors in T109/protected's multiply–subtract misses were 8 subtraction, 1 first partial product, 1 split operands. T106/diffuse had 1462/1,484 correct in its original batch-of-eight census and 1460/1,484 in this replay. 6 final predictions changed when replayed in the new batch arrangement. T107/diffuse had 1470/1,484 correct in its original batch-of-eight census and 1470/1,484 in this replay. 4 final predictions changed when replayed in the new batch arrangement. The first written errors in multiply–subtract fitting misses are listed by checkpoint in [the trace audit](error_stages.json). Arithmetic was checked only when reviewing finished traces.
