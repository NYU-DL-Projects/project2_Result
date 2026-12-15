# Later GRPO training-set performance

The highest fitting score in this replay was 1477/1,484 (99.53%), from T111/window. T109 protected scored 1,473/1,484 under the same protocol. This cutoff-bounded comparison included 8 of 8 completed endpoints.

Each frozen endpoint answered 1,484 fitting questions plus 16 separately reserved hard questions on the NVIDIA L4 with greedy decoding, bf16, batch 48, and a 128-token limit. The full train.csv count also includes the same endpoint’s existing 300 development predictions, originally evaluated in batches of eight.

| Checkpoint | Fitting /1,484 | Hard fitting /234 | Reserved /16 | Full train.csv /1,800 |
|---|---:|---:|---:|---:|
| [T111/first](../../train/12-07-14-56_D_grpo-reward-sampling-T111-fromT107-adjacent-digits/first/greedy-fitting/audit.json) | 1474 | 224 | 16 | 1784 |
| [T111/window](../../train/12-07-14-56_D_grpo-reward-sampling-T111-fromT107-adjacent-digits/window/greedy-fitting/audit.json) | 1477 | 227 | 16 | 1788 |
| [T112/ordinary](../../train/12-07-15-05_D_grpo-reward-sampling-T112-fromT109-sibling-forks/ordinary/greedy-fitting/audit.json) | 1473 | 223 | 15 | 1783 |
| [T112/guard-kl](../../train/12-07-15-05_D_grpo-reward-sampling-T112-fromT109-sibling-forks/guard-kl/greedy-fitting/audit.json) | 1476 | 226 | 16 | 1786 |
| [T113/equal](../../train/12-07-15-17_D_grpo-reward-sampling-T113-fromT107-factor-overlap/equal/greedy-fitting/audit.json) | 1470 | 220 | 15 | 1781 |
| [T113/shared](../../train/12-07-15-17_D_grpo-reward-sampling-T113-fromT107-factor-overlap/shared/greedy-fitting/audit.json) | 1468 | 219 | 14 | 1778 |
| [T114/equal](../../train/12-07-15-32_D_grpo-reward-sampling-T114-fromT113-native-ambiguity/equal/greedy-fitting/audit.json) | 1473 | 223 | 16 | 1784 |
| [T114/native](../../train/12-07-15-32_D_grpo-reward-sampling-T114-fromT113-native-ambiguity/native/greedy-fitting/audit.json) | 1475 | 225 | 16 | 1786 |

T111/first hard errors: 1 malformed final or trace, 8 subtraction, 1 split operands. T111/window hard errors: 1 malformed final or trace, 5 subtraction, 1 split operands. T112/ordinary hard errors: 9 subtraction, 2 addition. T112/guard-kl hard errors: 8 subtraction. T113/equal hard errors: 1 malformed final or trace, 10 subtraction, 2 first partial product, 1 split operands. T113/shared hard errors: 12 subtraction, 2 first partial product, 1 split operands. T114/equal hard errors: 2 malformed final or trace, 8 subtraction, 1 split operands. T114/native hard errors: 7 subtraction, 1 split operands, 1 malformed final or trace.

[Which full training answers changed, inside and outside the update groups](paired-training-changes.md)

[Full-response sampling on the remaining hard fitting errors](native-error-sampling.md)
