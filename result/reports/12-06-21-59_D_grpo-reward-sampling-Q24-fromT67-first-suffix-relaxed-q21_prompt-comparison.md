# Q24 · Ending-zero guidance across eight prompts

T77 equations-only produced the widest coverage under ending-zero guidance, with 81 correct linked draws over 59 distinct questions. T76 split-either had the most exact finals under ending-zero guidance (173/1,984). Forcing the zero reduced exact accuracy versus the matched free digit for all eight prompts. Across all eight forced-zero panels, 93 unique training expressions produced a correct linked final.

Frozen T67 distance step 60 ran on an NVIDIA L4. Each arm used the same 248 training expressions of the form two-digit × two-digit − two-digit, eight sampled draws per expression, temperature 1, seed 119 and a cap of 128 new tokens. An exact draw ended in the supplied integer according to the project parser. A linked correct draw also connected observable tens and ones branches to an addition, subtraction and the final integer. The checker followed the written numbers without evaluating intermediate arithmetic.

Unrestricted decoding allowed the model to write any opening. Both other conditions required the first line to open with an integer multiplied by a two-digit operand and an equals sign. The model chose the tens digit. In one condition it also chose the units digit, and in the other the units digit was forced to zero. Generation proceeded normally after that first equals sign. The 205-question subset excludes any question with an input factor ending in zero.

| Prompt | Unrestricted exact | Free digit exact | Ending zero exact | Free digit linked questions | Ending zero linked questions | Ending zero linked correct draws | Ending zero linked questions on 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original relaxed (split second) | 1106 | 939 | 171 | 0 | 0 | 0 | 0 |
| Q21 one-pass | 144 | 349 | 117 | 0 | 50 | 61 | 45 |
| Conditional two-digit | 1089 | 910 | 166 | 0 | 0 | 0 | 0 |
| T76 split-first | 1117 | 985 | 165 | 0 | 0 | 0 | 0 |
| T76 split-either | 1111 | 970 | 173 | 0 | 0 | 0 | 0 |
| Q22 verbal trailing-zero | 373 | 486 | 98 | 0 | 0 | 0 | 0 |
| T77 equations-only | — | 548 | 163 | 0 | 59 | 81 | 50 |
| Modified Q21 (your template) | 401 | 741 | 139 | 0 | 23 | 23 | 22 |

Exact columns count draws out of 1,984. Linked-question columns count distinct questions with at least one correct linked draw out of eight. Unrestricted columns use archived same-prompt draws where available. The T77 equations-only prompt has no comparable archived unrestricted panel. All new results are sampled training diagnostics. The scoring rule for project submissions uses a single ordinary greedy completion.

## Modified Q21

The six-line template matches the text supplied for this experiment. The tokenizer used 196 input tokens including the chat wrapper across the panel, within the 32,768-token context window. The 128-new-token cap was reached in 474, 116, 131 draws under unrestricted, free digit and forced zero respectively.

Across unrestricted, free-last-digit and forced-zero decoding, the modified prompt gave 401, 741, 139 exact finals and 2, 0, 23 distinct questions with a correct linked trace. Under the modified prompt, 16 distinct questions supplied both a finished correct linked trace and a correct direct trace. Under equations-only, 31 supplied both. The corrected prompt falls below the 30-pair threshold for a matched SFT comparison.

The earlier T79 experiment trained on 49 Q21 matched questions. Under ordinary greedy decoding on 50 multiply–subtract holdout questions, the split-trace SFT arm scored 0/50 and the direct-trace arm 15/50. Those results distinguish collection coverage from transfer to greedy inference. [T79 verification](../evaluations/checks/12-06-20-09_C_sft-grpo-T79-fromT67-split-direct_verification.json)

## Ordinary greedy decoding on the development holdout

The modified prompt scored 153/300 overall, 28/50 on multiply–subtract and 125/250 on the other five types. The original relaxed and conditional prompts scored 281/300 and 276/300. Modified outputs included 24 invalid finals, 123 parseable wrong answers and 3 token-cap hits.

| Question type | Original relaxed | Conditional | Modified Q21 | Modified invalid final | Modified token-cap hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| DD + DD | 50 | 50 | 19 | 1 | 0 |
| DD - DD | 50 | 50 | 29 | 0 | 0 |
| DD * D | 50 | 50 | 9 | 20 | 3 |
| DD + D * D | 50 | 47 | 34 | 1 | 0 |
| (DD - DD) * D | 50 | 50 | 34 | 0 | 0 |
| DD * DD - DD | 31 | 29 | 28 | 2 | 0 |

Each type has 50 questions. Against the original relaxed prompt, the modified wording gained 0 correct answers and lost 128 on the same IDs. [Greedy replay and failure counts](../evaluations/checks/12-06-22-13_D_grpo-reward-sampling-Q24-fromT67-first-suffix-free-q21_verification.json).

On the 100 addition-only or subtraction-only questions, the modified prompt produced an explicit multiplication between two integers in 50 responses. All 50 final answers were wrong. The original and conditional prompts produced zero such responses. For example, on 40 − 15 the model wrote 40 × 15 = 600, subtracted 15 and answered 585. The requested answer was 25.

## Failed draws under ending-zero guidance

A parseable wrong integer and an invalid final are disjoint. A token-cap hit can overlap either.

| Prompt | Invalid final | Parseable wrong integer | Token-cap hit | Both branches recognized | Fully linked regardless of final accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original relaxed (split second) | 107 | 1706 | 53 | 3 | 0 |
| Q21 one-pass | 820 | 1047 | 557 | 259 | 78 |
| Conditional two-digit | 163 | 1655 | 112 | 22 | 0 |
| T76 split-first | 101 | 1718 | 44 | 7 | 0 |
| T76 split-either | 85 | 1726 | 41 | 11 | 0 |
| Q22 verbal trailing-zero | 637 | 1249 | 50 | 9 | 1 |
| T77 equations-only | 377 | 1444 | 129 | 322 | 111 |
| Modified Q21 (your template) | 214 | 1631 | 131 | 221 | 30 |

Across forced-zero runs, the other seven prompts added 43 distinct expressions beyond the 50 already covered by the Q21 one-pass prompt. Multiple correct draws on one expression count once toward coverage.

## Exact prompt wording

### Original relaxed (split second)

```text
Calculate {expression}. Use standard order of operations. Show your calculation. You may use separate equation lines or a chain of equal expressions on one line. Finish every operation in the original expression before writing FINAL: followed by the integer answer on a separate line. To multiply two two-digit numbers, split the second number into tens and ones, multiply by each part, then add the partial products.
```

[Verified suffix results](../evaluations/checks/12-06-20-33_D_grpo-reward-sampling-Q24-fromT67-first-suffix-fixed-prompt_verification.json) · [Archived unrestricted draws](../evaluations/train/12-06-21-02_D_grpo-reward-sampling-Q24-fromT67-first-suffix-free-prompts/original.jsonl).

### Q21 one-pass

```text
Calculate {expression}. Use standard order of operations. Return all of the requested steps in one answer.
First, write a multiplication equation for the first factor times the tens part of the second factor.
Next, write a multiplication equation for the same first factor times the ones part of the second factor.
Then write the addition equation that combines the two partial products you wrote.
Finally, use the combined product to do the subtraction in the original expression. Write the subtraction equation and finish with FINAL: followed by your integer answer on a separate line.
```

[Verified suffix results](../evaluations/checks/12-06-19-57_D_grpo-reward-sampling-Q24-fromT67-first-suffix_verification.json) · [Archived unrestricted draws](../evaluations/train/12-06-17-26_D_grpo-reward-sampling-Q21-fromT67-staged-split/onepass.jsonl).

### Conditional two-digit

```text
Calculate {expression}. Use standard order of operations. Show your calculation. You may use separate equation lines or a chain of equal expressions on one line. Finish every operation in the original expression before writing FINAL: followed by the integer answer on a separate line. When doing 2-digit multiplication (both factors have two digits), split the second factor into tens and ones. Multiply the first factor by the tens part and by the ones part. Add the two partial products before continuing with any remaining operations.
```

[Verified suffix results](../evaluations/checks/12-06-21-20_D_grpo-reward-sampling-Q24-fromT67-first-suffix-conditional_verification.json) · [Archived unrestricted draws](../evaluations/train/12-06-21-02_D_grpo-reward-sampling-Q24-fromT67-first-suffix-free-prompts/conditional.jsonl).

### T76 split-first

```text
Calculate {expression}. Use standard order of operations. Show your calculation. You may use separate equation lines or a chain of equal expressions on one line. Finish every operation in the original expression before writing FINAL: followed by the integer answer on a separate line. To multiply two two-digit numbers, split the first number into tens and ones, multiply by each part, then add the partial products.
```

[Verified suffix results](../evaluations/checks/12-06-21-28_D_grpo-reward-sampling-Q24-fromT67-first-suffix-split-first_verification.json) · [Archived unrestricted draws](../evaluations/train/12-06-15-49_D_grpo-reward-sampling-T76-fromT67-split-bonus/first.jsonl).

### T76 split-either

```text
Calculate {expression}. Use standard order of operations. Show your calculation. You may use separate equation lines or a chain of equal expressions on one line. Finish every operation in the original expression before writing FINAL: followed by the integer answer on a separate line. To multiply two two-digit numbers, choose either number and split it into tens and ones, multiply by each part, then add the partial products.
```

[Verified suffix results](../evaluations/checks/12-06-21-35_D_grpo-reward-sampling-Q24-fromT67-first-suffix-split-either_verification.json) · [Archived unrestricted draws](../evaluations/train/12-06-15-49_D_grpo-reward-sampling-T76-fromT67-split-bonus/either.jsonl).

### Q22 verbal trailing-zero

```text
Calculate {expression}. Use equations only. For the tens multiplication, write the tens value with its trailing zero. Multiply by the ones digit separately. Add the two products, then subtract. End with FINAL: and your answer.
```

[Verified suffix results](../evaluations/checks/12-06-21-41_D_grpo-reward-sampling-Q24-fromT67-first-suffix-verbal-zero_verification.json) · [Archived unrestricted draws](../evaluations/train/12-06-17-52_D_grpo-reward-sampling-Q22-fromT67-trailing-zero/trailing-zero.jsonl).

### T77 equations-only

```text
Calculate {expression}. Use standard order of operations. Return all of the requested steps in one answer.
First, write a multiplication equation for the first factor times the tens part of the second factor.
Next, write a multiplication equation for the same first factor times the ones part of the second factor.
Then write the addition equation that combines the two partial products you wrote.
Finally, use the combined product to do the subtraction in the original expression. Write the subtraction equation and finish with FINAL: followed by your integer answer on a separate line.
Write equations only. Do not repeat the instructions or explain the steps. The only word in your answer should be FINAL.
```

[Verified suffix results](../evaluations/checks/12-06-21-49_D_grpo-reward-sampling-Q24-fromT67-first-suffix-equations-only_verification.json).

### Modified Q21 (your template)

```text
Calculate {expression}. Use standard order of operations. Show your calculation. You may use separate equation lines or a chain of equal expressions on one line. Finish every operation in the original expression before writing FINAL: followed by the integer answer on a separate line.
When doing mixed multiplication-then-subtraction calculation, return all of the requested steps in one answer.
First, write a multiplication equation for the first factor times the tens part of the second factor.
Next, write a multiplication equation for the same first factor times the ones part of the second factor.
Then write the addition equation that combines the two partial products you wrote.
Finally, use the combined product to do the subtraction in the original expression. Write the subtraction equation and finish with FINAL: followed by your integer answer on a separate line.
```

[Verified suffix results](../evaluations/checks/12-06-21-59_D_grpo-reward-sampling-Q24-fromT67-first-suffix-relaxed-q21_verification.json) · [Archived unrestricted draws](../evaluations/train/12-06-21-59_D_grpo-reward-sampling-Q24-fromT67-first-suffix-relaxed-q21/unrestricted.jsonl).
