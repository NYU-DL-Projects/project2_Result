"""Task settings and training-only sampling policies shared by the experiment notebooks."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite
import random
import re
from typing import Optional
from zoneinfo import ZoneInfo


GROUPS = {
    "A": ("Q00", "T00", "T02", "T14", "T15", "T16", "T17", "T41"),
    "B": ("T01", "T04", "T05", "T23", "T24", "T52"),
    "C": ("T03", "Q02", "T25", "Q06", "T28", "Q08", "T29", "T39", "T37", "Q11", "T40", "T44", "T45", "T46", "T47", "T48", "T49", "T55", "T56", "T58", "T59", "T60", "T61", "T63", "T64", "T65", "T116", "T117", "T118", "T120", "T121", "T122", "T123", "T124", "T125", "T126", "T131", "T132", "T133", "T134", "T135", "T136", "T137", "T78", "T79"),
    "D": ("T06", "T07", "T08", "T09", "T10", "T26", "Q09", "T30", "T31", "T32", "T35", "T36", "Q13", "T50", "T51", "T53", "T57", "T62", "T66", "T67", "T68", "T69", "T70", "T71", "T72", "T73", "T74", "T75", "T76", "Q21", "Q22", "T77", "Q23", "Q24", "T80", "T81", "T82", "T83", "T84", "T85", "T86", "T87", "T88", "T89", "T90", "T91", "T92", "T93", "T94", "T95", "T96", "T97", "T98", "T99", "T100", "T101", "T102", "T103", "T104", "T105", "T106", "T107", "T108", "T109", "T110", "T111", "T112", "T113", "T114"),
    "E": ("T11", "T12", "T13", "T42", "T43", "T54", "T115", "T119", "T127", "T128", "T129", "T130"),
    "F": ("T18", "T19", "T27", "Q01", "Q07", "Q10", "Q12", "Q14", "Q15", "Q16", "Q18", "Q19", "Q20", "Q25", "Q26", "Q27", "Q28", "Q29", "Q30", "Q31", "Q32", "Q34"),
    "G": ("Q03", "Q04", "Q05", "T20", "T21", "T22", "T33", "T34", "T38"),
}

GROUP_NAMES = {"A": "A_baseline-optimization", "B": "B_lora-allocation", "C": "C_sft-grpo",
               "D": "D_grpo-reward-sampling", "E": "E_training-curriculum", "F": "F_prompt-generation",
               "G": "G_research-main-line"}
DESCRIPTIONS = {
    "T114": "native-ambiguity",
    "T113": "factor-overlap",
    "T112": "sibling-forks",
    "T111": "adjacent-digits",
    "T110": "repeat-margin",
    "T109": "protect-decisions",
    "T108": "challenger-digits",
    "T107": "greedy-decisions",
    "T106": "confirmed-forks",
    "T105": "product-probe",
    "T104": "subtraction-fork",
    "T103": "adaptive-error",
    "T102": "terminal-action",
    "T101": "decimal-places",
    "T100": "terminal-flips",
    "T99": "anchor-branches",
    "T98": "pooled-forks",
    "T97": "error-exploration",
    "T96": "greedy-rescues",
    "T95": "unanimous-opening",
    "T94": "single-rival",
    "T93": "later-digits",
    "T92": "history-forks",
    "T91": "digit-forks",
    "T90": "linked-outcomes",
    "T89": "mixed-opening",
    "T88": "tens-place",
    "T87": "opening-credit",
    "T86": "retain-chain",
    "T85": "branch-odds",
    "T84": "first-branch",
    "T83": "stop",
    "T82": "literal-split",
    "T81": "guided-split",
    "T80": "q21-hierarchy",
    "T79": "split-direct",
    "Q24": "first-suffix",
    "Q25": "greedy-train",
    "Q29": "repetition-penalty",
    "Q30": "verify-probe",
    "Q31": "dtype-check",
    "Q32": "sampled-validation",
    "Q34": "checkpoint-average",
    "Q26": "format-probe",
    "Q27": "format-probe",
    "Q28": "format-probe",
    "Q23": "equation-layout",
    "T78": "reuse-repeat",
    "T77": "partial-products",
    "Q22": "trailing-zero",
    "Q21": "staged-split",
    "T76": "split-bonus",
    "T75": "final-error-tails",
    "T74": "negative-rivals",
    "T73": "target-temperature",
    "T72": "working-digits",
    "T71": "miss-suppression",
    "T70": "token-entropy",
    "T69": "history-baseline",
    "T68": "miss-rank",
    "T67": "error-groups",
    "T66": "soft-pilot",
    "Q18": "equations", "Q19": "products", "Q20": "chains", "T64": "matched-warmup", "T63": "fresh-hierarchy", "T62": "capped-error", "T59": "mixed", "T58": "chains", "T57": "product", "T56": "equations",
    "T53": "branches", "T52": "expanded", "T51": "mixed-questions", "T50": "format-only", "Q14": "verbal-four", "Q15": "worksheet", "Q16": "compact", "T48": "chain", "T49": "verbatim-partials",
    "Q00": "frozen-greedy", "T00": "grpo-r8", "T01": "qv-r4-a8", "T02": "grpo-900",
    "T03": "sft1-grpo150", "T04": "qkvo-r4-a8", "T05": "qv-r8-a8", "T06": "binary-reward",
    "T07": "length-penalty", "T08": "eight-completions", "T09": "temp-1p1", "T10": "kl-0p01",
    "T11": "easy-first-900", "T12": "hard-weighted", "T13": "mixed-reward-pool",
    "T14": "lr-1e-5", "T15": "cosine", "T16": "accum8-75", "T17": "adafactor",
    "T18": "no-numeric-example", "T19": "rollout-96", "Q02": "sft-only", "Q01": "greedy-test",
    "Q13": "partials-g8", "Q12": "holdout", "T43": "carry-replay", "T44": "uniform", "T46": "split-subtract", "Q11": "partials", "T40": "partials", "T41": "uniform-low", "T42": "mixed-slots",
    "T39": "uniform", "Q10": "partial-products", "Q08": "draws8-16", "Q09": "step-pilot", "T30": "order", "T31": "prefix-four", "T32": "units-digit",
    "T35": "reference", "T36": "order",
    "Q03": "frozen-128-failures", "Q04": "train-pass-rates", "Q05": "prompt-selection",
    "Q07": "one-intermediate-step", "Q06": "rft-sft-only", "T20": "lr-sweep", "T21": "main-recipe", "T22": "difficulty-filter",
    "T23": "all-linear-r1-a32", "T24": "qvr4-a16", "T25": "rft-sft-grpo",
    "T26": "soft-length", "T27": "tokens-128", "T28": "twoop-weight2", "T29": "mistakes",
    "T33": "mlpr2-g16", "T34": "full-focused", "T37": "balanced-rft", "T38": "focused-split",
    "T45": "expanded-partials", "T47": "clean-full1800", "T54": "focused-replay", "T115": "focused-replay", "T119": "replay-distance", "T127": "focused-correctness", "T128": "focused-correctness", "T129": "subtract-focus", "T130": "clean-root", "T131": "script-traces", "T132": "script-single", "T133": "stable-grpo", "T134": "carry-free", "T135": "steady-sft", "T136": "digit-weights", "T137": "steady-digits", "T55": "fine-steps",
    "T60": "clean-partials", "T61": "clean-lineage", "T65": "split-subtraction", "T116": "hundred-complement", "T117": "digit-chunks", "T118": "fixed-chunks", "T120": "self-collected", "T121": "recollected", "T122": "hundreds-routed", "T123": "merged-complement", "T124": "unscaled-correctness", "T125": "borrow-routed", "T126": "unscaled-correctness",
}

# Direct predecessors other than the T00 default. A source run replaces the predecessor, except when
# SOURCE_RUN only supplies sampled data (a Q04 run for T22, T25 and T37).
PARENTS = {"T114": "T113", "T113": "T107", "T112": "T109", "T111": "T107", "T110": "T106", "T109": "T107", "T108": "T106", "T107": "T106", "T106": "T104", "T105": "T104", "T104": "T103", "T103": "T92", "T102": "T92", "T101": "T92", "T100": "T92", "T99": "T95", "T98": "T92", "T97": "T92", "T96": "T92", "T95": "T92", "T94": "T92", "T93": "T92", "T92": "T90", "T91": "T90", "T90": "T89", "T89": "T87", "T88": "T87", "T87": "T86", "T86": "T84", "T85": "T84", "T84": "T83", "T83": "T82", "T82": "T81", "T81": "T67", "T80": "T67", "T79": "T67", "Q24": "T67", "Q23": "T67", "T78": "T67", "T77": "T67", "Q22": "T67", "Q21": "T67", "T76": "T67", "T75": "T70", "T74": "T70", "T73": "T70", "T72": "T70", "T71": "T70", "T70": "T62", "T69": "T62", "T68": "T62", "T67": "T66", "T66": "T64", "T65": "T61", "T62": "T56", "T63": "T58", "T64": "T63", "T04": "T01", "T11": "T02", "Q03": "Q00", "Q04": "Q00", "Q05": "Q00",
           "T21": "T20", "T22": "T21", "T25": "T21", "T26": "T21", "T28": "T03",
           "T33": "T21", "T34": "T33", "T35": "T21", "T36": "T21", "T37": "T25", "T38": "T33",
           "T45": "T40", "T47": "T45", "T48": "T35", "T49": "T48", "T50": "T48", "T51": "T48", "T52": "T48", "T53": "T48", "T54": "T47", "T115": "T61", "T119": "T116", "T120": "T116", "T121": "T115", "T122": "T121", "T123": "T120", "T124": "T121", "T125": "T121", "T126": "T123", "T127": "T124", "T128": "T116", "T129": "T121", "T130": "T121", "T116": "T61", "Q26": "T61", "T117": "T61", "Q27": "T61", "T118": "T61", "Q28": "T61", "T55": "T47", "T56": "T48", "Q18": "T48", "Q19": "T56", "Q20": "T56", "T57": "T56", "T58": "T48", "T59": "T56", "T61": "T60"}
# Tasks that read one exact saved run, and the tasks that run may come from. Q01 and Q25 accept any training run.
SOURCES = {t: ("T03",) for t in ("Q09", "T30", "T31", "T32")}
SOURCES.update({"T130": ("T121",), "T129": ("T121",), "T128": ("T116",), "T127": ("T124",), "T126": ("T123",), "T125": ("T121",), "T124": ("T121",), "T122": ("T121",), "T123": ("T120",), "T121": ("T115",), "T120": ("T116",), "T119": ("T116",), "T118": ("T61",), "Q28": ("T61",), "T117": ("T61",), "Q27": ("T61",), "T116": ("T61",), "Q26": ("T61",), "T115": ("T61",), "T114": ("T113",), "T113": ("T107",), "T112": ("T109",), "T111": ("T107",), "T110": ("T106",), "T109": ("T107",), "T108": ("T106",), "T107": ("T106",), "T106": ("T104",), "T105": ("T104",), "T104": ("T103",), "T103": ("T92",), "T102": ("T92",), "T101": ("T92",), "T100": ("T92",), "T99": ("T95",), "T98": ("T92",), "T97": ("T92",), "T96": ("T92",), "T95": ("T92",), "T94": ("T92",), "T93": ("T92",), "T92": ("T90",), "T91": ("T90",), "T90": ("T89",), "T89": ("T87",), "T88": ("T87",), "T87": ("T86",), "T86": ("T84",), "T85": ("T84",), "T84": ("T83",), "T83": ("T82",), "T82": ("T81",), "T81": ("T67",), "T80": ("T67",), "T79": ("T67",), "Q24": ("T67",), "Q23": ("T67",), "T78": ("T67",), "T77": ("T67",), "Q22": ("T67",), "Q21": ("T67",), "T76": ("T67",), "T75": ("T70",), "T74": ("T70",), "T73": ("T70",), "T72": ("T70",), "T71": ("T70",), "T70": ("T62",), "T69": ("T62",), "T68": ("T62",), "T67": ("T66",), "T66": ("T64",), "T65": ("T61",), "T64": ("T63",), "T63": (), "T62": ("T56",), "T61": ("T60",), "T60": ("T36",), "T59": ("T56",), "Q20": ("T56",), "T58": ("T48",), "T57": ("T56",), "Q18": ("T48",), "Q19": ("T56",), "T56": ("T48",), "T55": ("T47",), "T54": ("T47",), "T53": ("T48",), "T52": ("T48",), "Q16": ("T48",), "T51": ("T48",), "Q15": ("T48",), "T50": ("T48",), "Q14": ("T48",), "T49": ("T48",), "T48": ("T35",), "Q13": ("T40",), "Q12": ("T40",), "T43": ("T40",), "T44": ("T40",), "T46": ("T44",)})
SOURCES.update({t: ("T39",) for t in ("Q11", "T40", "T41", "T42")})
SOURCES.update({"T39": ("T36",), "Q10": ("T36",), "Q08": ("T03",), "Q07": ("T03",), "Q02": ("T03", "T28", "T29"), "T29": ("T03",), "T03": ("T03",), "T18": ("T18",), "Q06": ("T25", "T37"),
           "T22": ("Q04",), "T25": ("Q04", "T25"), "T37": ("Q04", "T37")})
SOURCE_REQUIRED = ("Q34", "Q32", "Q31", "T130", "T129", "T128", "T127", "T126", "T125", "T124", "T122", "T123", "T121", "T120", "T119", "Q30", "Q29", "T118", "Q28", "T117", "Q27", "T116", "Q26", "T115", "T114", "T113", "T112", "T111", "T110", "T109", "Q25", "T108", "T107", "T106", "T105", "T104", "T103", "T102", "T101", "T100", "T99", "T98", "T97", "T96", "T95", "T94", "T93", "T92", "T91", "T90", "T89", "T88", "T87", "T86", "T85", "T84", "T83", "T82", "T81", "T80", "T79", "Q24", "Q23", "T78", "T77", "Q22", "Q21", "T76", "T75", "T74", "T73", "T72", "T71", "T70", "T69", "T68", "T67", "T66", "T65", "T61", "T60", "Q20", "Q19", "Q18", "T55", "T54", "Q16", "Q15", "Q14", "Q13", "Q12", "T43", "T44", "T46", "Q11", "T40", "T41", "T42", "T39", "Q10", "Q09", "T30", "T31", "T32", "T29", "Q08", "Q07", "Q01", "Q02", "Q06", "T22", "T25", "T37")
DATA_SOURCES = {"T22": "Q04", "T25": "Q04", "T37": "Q04"}
# Supervised warm starts and the evaluation task that scores each saved SFT stage.
WARM_STARTS = {"T135": "trace_sft", "T136": "trace_sft", "T137": "trace_sft", "T134": "trace_sft", "T133": "trace_sft", "T131": "trace_sft", "T132": "trace_sft", "T125": "trace_sft", "T122": "trace_sft", "T123": "trace_sft", "T121": "trace_sft", "T120": "trace_sft", "T118": "trace_sft", "T117": "trace_sft", "T116": "trace_sft", "T65": "trace_sft", "T61": "trace_sft", "T60": "trace_sft", "T55": "trace_sft", "T47": "trace_sft", "T45": "trace_sft", "T40": "trace_sft", "T39": "trace_sft", "T03": "answer_sft", "T25": "rft_sft", "T28": "answer_sft", "T29": "continued_sft", "T37": "rft_sft"}
SFT_EVALUATIONS = {"T03": "Q02", "T25": "Q06", "T28": "Q02", "T29": "Q02", "T37": "Q06"}
SFT_SETTINGS = {
    "T03": {"epochs": 1, "optimizer": "adamw_torch", "lr": 5e-5, "scheduler": "linear", "warmup_steps": 0,
            "microbatch": 2, "accumulation": 4, "effective_batch": 8, "updates": 225,
            "targets": "FINAL: <provided answer> followed by EOS"},
    # Alpha 32 doubles T03's alpha 16, so half of T03's LR keeps the same alpha x LR update size.
    "T25": {"epochs": 1, "optimizer": "adamw_torch", "lr": 2.5e-5, "scheduler": "linear", "warmup_steps": 0,
            "microbatch": 8, "accumulation": 1, "effective_batch": 8,
            "targets": "the frozen model's own finished completion whose parsed answer equals the "
                       "provided label, followed by EOS"},
}
SFT_SETTINGS["T39"] = {**SFT_SETTINGS["T25"], "updates": 60, "examples": 480,
                       "targets": "verbatim checked T36 training rollout, one per question, followed by EOS"}
SFT_SETTINGS["T28"] = {**SFT_SETTINGS["T03"], "epochs": 2, "updates": 450, "two_operation_target_weight": 2}
SFT_SETTINGS["T29"] = {**SFT_SETTINGS["T03"], "updates": 60, "examples": 480}
SFT_SETTINGS["T37"] = {**SFT_SETTINGS["T25"], "balance_templates": True, "prefer_steps": True}
# Evaluations that start from the frozen base yet take a PARAMETERS override: Q04 samples under a chosen prompt.
EVALUATION_PARAMETERS = {"Q13": (), "Q12": (), "Q11": (), "Q10": (), "Q04": ("prompt",)}


SFT_SETTINGS["T40"] = {**SFT_SETTINGS["T39"], "targets": "T39 uniform with 67 verbatim verified partial-product replacements"}
SFT_SETTINGS["T45"] = {**SFT_SETTINGS["T25"], "updates": 185, "examples": 1474,
                       "targets": "1,474 verbatim strictly verified dev-split model traces (224 four-equation DD * DD - DD partial products + 1,250 other five templates) from archived T40/T39 training rollouts"}
SFT_SETTINGS["T47"] = {**SFT_SETTINGS["T25"], "updates": 224, "examples": 1792,
                       "targets": "1,792 verbatim full-train model traces filtered strictly by train.csv final answer + surface format (zero intermediate Python arithmetic; 292 DD * DD - DD partial products + 1,500 other five templates)"}
SFT_SETTINGS["T55"] = {**SFT_SETTINGS["T25"],
                       "targets": "one verbatim trace per covered train.csv question in the T55 shape (split two-digit "
                                  "by one-digit products, rewritten last subtraction): T47's trace where it already "
                                  "fits, otherwise a T47-sampled completion from a surface-split skeleton prompt; kept "
                                  "by final answer and surface shape only"}
SFT_SETTINGS["T60"] = {**SFT_SETTINGS["T39"],
                       "targets": "T39's uniform selection of verbatim T36 training rollouts without its arithmetic check, "
                                  "each DD * DD - DD trace replaced by a verbatim T36 partial-product draw (Q11 prompts "
                                  "and schedule); kept by final answer and surface structure only"}
SFT_SETTINGS["T61"] = {**SFT_SETTINGS["T25"],
                       "targets": "T47's corpus rule over T60's SFT examples, rollouts and holdout predictions plus the "
                                  "T35 holdout predictions; final answer and surface format only"}
SFT_SETTINGS["T65"] = {**SFT_SETTINGS["T25"],
                       "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace written by "
                                  "T61 with its last subtraction split into tens then ones, filled in one blank at a "
                                  "time after T61's own first three lines; final answer and surface shape only"}
SFT_SETTINGS["T116"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace written by "
                                   "T61 with its last subtraction taken through the hundred (S - 100, 100 - c, their "
                                   "sum), filled in one blank at a time after T61's own opening; final answer and "
                                   "surface shape only"}
SFT_SETTINGS["T117"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace written by "
                                   "T61 with every addition and subtraction above two digits done in two-digit chunks "
                                   "(carries and borrows on their own lines), filled in one blank at a time after T61's "
                                   "own products; final answer and surface shape only"}
SFT_SETTINGS["T118"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace in T117's "
                                   "two-digit chunks with a fixed set of lines (the addition above the last two digits "
                                   "and the carry back always written, + 0 when there is no carry), filled in one blank "
                                   "at a time after T61's own products; final answer and surface shape only"}
SFT_SETTINGS["T120"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace in T116's "
                                   "format (S - 100, 100 - c, their sum) filled in one blank at a time by a saved T116 "
                                   "adapter after its own opening, with a fourth round of 128 draws at 1.0; final "
                                   "answer and surface shape only"}
SFT_SETTINGS["T121"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace in T61's "
                                   "partial products, or a one-line product when the second factor ends in 0, written "
                                   "by a saved T115 adapter (the one-line traces filled in one blank at a time), with "
                                   "T61's trace where no round covers the question; final answer and surface shape "
                                   "only"}
SFT_SETTINGS["T122"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace ends with "
                                   "T61's single subtraction when the product it wrote has 0 hundreds and with T116's "
                                   "lines through the hundred otherwise, read from the saved corpora of T121, T120 "
                                   "and T116 (then T61's own trace); final answer and surface shape only"}
SFT_SETTINGS["T123"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace in T116's "
                                   "format, from the union of the saved T120 and T116 corpora; final answer and "
                                   "surface shape only"}
SFT_SETTINGS["T125"] = {**SFT_SETTINGS["T25"],
                        "targets": "T61's traces for the five unchanged templates; each DD * DD - DD trace ends with "
                                   "T116's lines through the hundred when the product it wrote has last two digits "
                                   "below the subtrahend and with T61's single subtraction otherwise, read from the "
                                   "saved corpora of T121, T120 and T116 (then T61's own trace); final answer and "
                                   "surface shape only"}
SFT_SETTINGS["T131"] = {**SFT_SETTINGS["T25"],
                        "targets": "a script-written solution for every train.csv question (course staff, 2026-12-11): "
                                   "products split by the multiplicand's tens and ones on one line; DD * DD - DD "
                                   "ends by borrowing a hundred from the product; final answer checked against the "
                                   "label with the course parser"}
SFT_SETTINGS["T133"] = SFT_SETTINGS["T131"]  # T131's SFT exactly; T133 changes GRPO only.
SFT_SETTINGS["T134"] = {**SFT_SETTINGS["T131"],
                        "targets": "T131's script-written solutions with the partial products summed leading place "
                                   "first, then the rest, and a hundred borrowed only when the product's last two "
                                   "digits are below the subtrahend (carry-free, node 10)"}
# Node 11 (12-12, agy, GPT and Claude): T131's corpus and GRPO, with the SFT changed. T135 steadies it (agy: three
# epochs, a 30-step warm-up, cosine decay and weight decay 0.01; T131's SFT had none and its early gradient norms reached
# 20-35). T136 weighs the hundreds and thousands digits of every addition result 3x in the loss (GPT: most wrong Q32
# samples first differ there). T137 does both. They are screened by their SFT alone over seeds 42, 43 and 44.
SFT_SETTINGS["T135"] = {**SFT_SETTINGS["T131"], "scheduler": "cosine", "warmup_steps": 30, "weight_decay": 0.01}
SFT_SETTINGS["T136"] = {**SFT_SETTINGS["T131"], "addition_digit_weights": True}
SFT_SETTINGS["T137"] = {**SFT_SETTINGS["T135"], "addition_digit_weights": True}
SFT_SETTINGS["T132"] = {**SFT_SETTINGS["T131"],
                        "targets": "T131's script-written solutions with the last DD * DD - DD step as one "
                                   "subtraction, as T61 and T121 write it"}
# Tasks trained on script-written solutions of the training questions from a fresh LoRA on the frozen base, and the
# format of their last multiply-subtract step (`script_traces.py`). Their GRPO reward reads the same solutions.
SCRIPT_TRACE_TASKS = {"T131": "borrow-hundred", "T132": "single-subtract", "T133": "borrow-hundred", "T134": "carry-free",
                      "T135": "borrow-hundred", "T136": "borrow-hundred", "T137": "borrow-hundred"}
# Questions per GRPO update for each script-trace task, by template ("other" draws from the templates not named). T131
# and T132 put 5 of 8 on DD * DD - DD (node 8); T133 puts 3 on it and 1 on each other template, so 300 updates cover
# every multiply-subtract question three times and every other training question once (node 9, 12-12).
SCRIPT_SCHEDULE_SLOTS = {
    "T131": {"DD * DD - DD": 5, "DD * D": 1, "(DD - DD) * D": 1, "other": 1},
    "T133": {"DD * DD - DD": 3, "DD * D": 1, "(DD - DD) * D": 1, "DD + DD": 1, "DD - DD": 1, "DD + D * D": 1},
}
SCRIPT_SCHEDULE_SLOTS["T132"] = SCRIPT_SCHEDULE_SLOTS["T131"]
SCRIPT_SCHEDULE_SLOTS["T134"] = SCRIPT_SCHEDULE_SLOTS["T133"]
SCRIPT_SCHEDULE_SLOTS.update({task: SCRIPT_SCHEDULE_SLOTS["T131"] for task in ("T135", "T136", "T137")})
# Tasks screened by their SFT alone (run_task(..., sft_only=True)): SFT, its greedy validation and Q32's sampling of the
# SFT adapter, without GRPO; a variant that passes node 11's screen then runs its full recipe.
SFT_SCREEN_TASKS = ("T135", "T136", "T137")
# Seeds a fixed-recipe script-trace task may run at besides 42, each under a CHANGE ending in `seed<n>` (node 9 asks
# for three seeds of each recipe it compares).
SCRIPT_TRACE_SEEDS = (43, 44)
SCRIPT_REWARDS = {"script_borrow_hundred": "borrow-hundred", "script_single_subtract": "single-subtract",
                  "script_carry_free": "carry-free"}
# Tasks that train a fresh LoRA. Their source run only supplies traces or a sampling adapter, never a warm start.
FRESH_FROM_SOURCE = ("T40", "T55", "T60", "T61", "T65", "T116", "T117", "T118", "T120", "T121", "T122", "T123", "T125")
# Tasks whose SFT runs for the recipe's `sft_epochs` (1 unless a run overrides it), not a fixed count. A fresh-LoRA
# trace task may lengthen its SFT with PARAMETERS {"sft_epochs": n} under its own CHANGE suffix.
RECIPE_SFT_EPOCHS = ("T03", *FRESH_FROM_SOURCE, *SCRIPT_TRACE_TASKS)
# The only recipe fields a fixed-seed fresh-LoRA trace task may override, each under its own CHANGE suffix: the SFT
# length, and GRPO's sampling temperature and learning rate (T118 lost its format under GRPO at 1.0 and 3e-5).
FRESH_TRACE_OVERRIDES = ("sft_epochs", "temperature", "lr")
# Tasks that collect a finer trace format with their parent adapter, and the helper module that does it.
FORMAT_TASKS = {"T55": "fine_steps", "T65": "fill_in_subtraction", "T116": "fill_in_complement", "T117": "fill_in_chunks", "T118": "fill_in_fixed_chunks", "T120": "fill_in_complement_self", "T121": "fill_in_partials", "T122": "fill_in_routed", "T123": "fill_in_complement_merged", "T125": "fill_in_borrow_routed"}
# Format modules built on another format module; that module is copied and pinned with them.
FORMAT_BASES = {"fill_in_fixed_chunks": ("fill_in_chunks",), "fill_in_complement_self": ("fill_in_complement",),
                "fill_in_routed": ("fill_in_complement", "fill_in_partials"),
                "fill_in_complement_merged": ("fill_in_complement", "fill_in_routed", "fill_in_partials"),
                "fill_in_borrow_routed": ("fill_in_complement", "fill_in_routed", "fill_in_partials")}
# Tasks whose GRPO starts from the source run's saved SFT adapter instead of training a new one: the SFT stage, its
# corpus and its SFT-only score are the source run's, so a difference comes from GRPO alone.
SFT_CONTINUATIONS = ("T124", "T126", "T129", "T130")
# Final-submission candidates: their task notebooks stay directly in Archive/ whatever their age (revision of December 8,
# 2026). Every other notebook follows the rule of the latest three per group.
SUBMISSION_CANDIDATES = ("T61", "T65", "T115", "T116", "T120", "T123")
# Evaluations of any saved training run with its own final adapter: the Q01 test export, Q25 greedy decoding of the
# training questions, Q29 decoding with the repetition penalty at 1.0 and 1.1, Q30 probing a self-check, and Q31
# decoding validation again in fp32 and fp16, each paired with the run's saved predictions, before a final choice;
# Q32 samples every validation question 16 times at temperature 1.0 with each saved adapter of the run (node 9);
# Q34 averages the run's second-half GRPO checkpoints into one adapter and scores it as Q32 and greedily (node 11).
RUN_EVALUATIONS = ("Q01", "Q25", "Q29", "Q30", "Q31", "Q32", "Q34")
Q32_SAMPLES, Q32_SEED = 16, 42  # Samples per validation question and one sampling seed for every adapter.
# Collection-only probes: run a format task's fill-in collection from its source adapter and stop.
FORMAT_PROBES = {"Q26": "T116", "Q27": "T117", "Q28": "T118"}
# Fixed recipes run at seed 42 and repeated at seed 43 under a run suffix ending in `seed43`; fresh-LoRA trace tasks
# may also override the fields in FRESH_TRACE_OVERRIDES.
SEED_PAIRED_TASKS = ("T65", "T115", "T116", "T117", "T118", "T119", "T120", "T121", "T122", "T123", "T124", "T125", "T126", "T127", "T128", "T129", "T130")

def preceding_task(task, source_task=None):
    if source_task and DATA_SOURCES.get(task) != source_task:
        return source_task
    if task in SOURCE_REQUIRED and task not in DATA_SOURCES:
        raise ValueError(f"Choose a source run for {task}")
    if task in ("T00", "Q00"):
        return task
    return PARENTS.get(task, "T00")


def notebook_stem(group_name, task, parent, feature=""):
    if (not re.fullmatch(r"[A-Z]_[a-z0-9]+(?:-[a-z0-9]+)*", group_name)
            or not all(re.fullmatch(r"[TQ][0-9]{2,}", item) for item in (task, parent))):
        raise ValueError("Invalid group, task or direct predecessor")
    if feature != "" and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+){0,2}", feature):
        raise ValueError("Notebook feature must be empty or contain one to three hyphen-separated keywords")
    stem = f"{group_name}-{task}-from{parent}"
    return f"{stem}-{feature}" if feature else stem


def allocate_run(configs, group_name, task, parent, description="", started=None, *, notebook_feature=""):
    """Reserve a timestamped notebook stem, with an optional run change and a collision counter."""
    stem = notebook_stem(group_name, task, parent, notebook_feature)
    if description != "" and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)?", description):
        raise ValueError("Run change must be empty or contain one or two hyphen-separated keywords")
    if description:
        stem += f"-{description}"
    zone = ZoneInfo("America/New_York")
    stamp = (started or datetime.now(zone)).astimezone(zone).strftime("%m-%d-%H-%M")
    prefix = f"{stamp}_{stem}"
    configs.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while True:
        name = prefix if attempt == 1 else f"{prefix}-r{attempt}"
        folder = configs / name
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            attempt += 1


ALL_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
# LoRA parameters per unit rank in one layer: input plus output width of each Qwen2.5-0.5B projection.
LORA_WIDTHS = {"q_proj": 1792, "k_proj": 1024, "v_proj": 1024, "o_proj": 1792,
               "gate_proj": 5760, "up_proj": 5760, "down_proj": 5760}


@dataclass(frozen=True)
class Recipe:
    sft_epochs: int = 1
    steps: int = 150
    rank: int = 8
    alpha: int = 16
    targets: tuple = ("q_proj", "v_proj")
    lr: float = 2e-5
    scheduler: str = "linear"
    optimizer: str = "adamw_torch"
    microbatch: int = 2
    accumulation: int = 4
    group_size: int = 4
    temperature: float = 0.9
    beta: float = 0.02
    training_tokens: int = 64
    reward: str = "starter"
    sampling: str = "shuffled"
    prompt: str = "starter"
    # The defaults below reproduce what the first 23 tasks already did.
    greedy_tokens: int = 64
    max_prompt_length: int = 128
    loss_type: str = "grpo"
    epsilon_high: Optional[float] = None
    scale_rewards: bool = True
    mask_truncated: bool = False
    pool: str = "all"  # all | outside_holdout | full_all | difficulty_filter | self_difficulty_filter | full_difficulty_filter
    passes: int = 0  # 0 trains for `steps` updates; n trains n passes over the training pool
    save_every: int = 0  # 0 saves only the final adapter
    mlp_rank: Optional[int] = None  # None uses `rank` on all targets; int overrides rank on MLP projections
    warmup_steps: int = 0  # GRPO updates of linear learning-rate warm-up (T133); SFT keeps its own setting

    @property
    def trainable_count(self):
        return 24 * sum((self.mlp_rank if self.mlp_rank is not None and target in MLP_TARGETS else self.rank)
                        * LORA_WIDTHS[target] for target in self.targets)

    @property
    def prompts_per_step(self):
        return self.microbatch * self.accumulation // self.group_size


TWO_STAGE_POOLS = ("difficulty_filter", "self_difficulty_filter", "full_difficulty_filter")
FULL_MAIN_POOLS = ("full_all", "full_difficulty_filter")
REFERENCE_REWARD_TASKS = ("T39", "T40", "T41", "T42", "T45", "T47", "T54", "T55", "T60", "T61", "T65", "T115", "T116", "T117", "T118", "T119", "T120", "T121", "T122", "T123", "T124", "T125", "T126", "T127", "T128", "T129", "T130", "T131", "T132", "T133", "T134", "T135", "T136", "T137")
# GRPO continuations of a saved full-pool run on a schedule that favours its imperfect training questions.
FOCUSED_REPLAY_TASKS = ("T54", "T115", "T119", "T127", "T128")
# GRPO from a saved SFT whose updates put 6 of 8 questions on DD * DD - DD (all 300 in turn) and 2 on the other templates.
MULTIPLY_SUBTRACT_FOCUS_TASKS = ("T129", "T130")
# Tasks whose GRPO draws its questions from a fixed prompt-schedule.json written by the workflow.
SCHEDULED_GRPO_TASKS = ("T42", *FOCUSED_REPLAY_TASKS, *MULTIPLY_SUBTRACT_FOCUS_TASKS, *SCRIPT_TRACE_TASKS)


# Research main line: all-linear rank 1 at fixed alpha 32, 128 tokens in training and evaluation, eight
# completions for each of eight prompts per update, Clip-Higher, no KL term and a checkpoint every 25 updates
# chosen on the training holdout.
MAIN = {"rank": 1, "alpha": 32, "targets": ALL_LINEAR, "lr": 3e-5, "microbatch": 16, "accumulation": 4,
        "group_size": 8, "temperature": 1.0, "beta": 0.0, "training_tokens": 128, "greedy_tokens": 128,
        "max_prompt_length": 256, "loss_type": "bnpo", "epsilon_high": 0.28, "scale_rewards": True,
        "mask_truncated": False, "pool": "outside_holdout", "passes": 2, "save_every": 25}

CHANGES = {
    "T114": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "native_ambiguity",
            "steps": 4, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 4, "max_prompt_length": 512},
    "T113": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "factor_overlap",
            "steps": 4, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 4, "max_prompt_length": 512},
    "T112": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "sibling_forks",
            "steps": 4, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 4, "max_prompt_length": 512},
    "T111": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "adjacent_digits",
            "steps": 4, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 4, "max_prompt_length": 512},
    "T110": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "repeat_margin",
            "steps": 6, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 6, "max_prompt_length": 512},
    "T109": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "protect_decisions",
            "steps": 3, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 3, "max_prompt_length": 512},
    "T108": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "challenger_digits",
            "steps": 3, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 3, "max_prompt_length": 512},
    "T107": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "greedy_decisions",
            "steps": 3, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 3, "max_prompt_length": 512},
    "T106": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "confirmed_forks",
            "steps": 3, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 3, "max_prompt_length": 512},
    "T105": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "product_probe",
            "steps": 39, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 39, "max_prompt_length": 512},
    "T104": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "subtraction_fork",
            "steps": 39, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 39, "max_prompt_length": 512},
    "T103": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "adaptive_error",
            "steps": 39, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 39, "max_prompt_length": 512},
    "T102": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "terminal_action",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T101": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "decimal_places",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T100": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "terminal_flips",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T99": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "anchor_branches",
            "steps": 40, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 40, "max_prompt_length": 512},
    "T98": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "pooled_forks",
            "steps": 66, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 66, "max_prompt_length": 512},
    "T97": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "error_exploration",
            "steps": 117, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 117, "max_prompt_length": 512},
    "T96": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "greedy_rescues",
            "steps": 64, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 64, "max_prompt_length": 512},
    "T95": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "unanimous_opening",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T94": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "single_rival",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T93": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "later_digits",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T92": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "history_forks",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T91": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "digit_forks",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T90": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "linked_outcomes",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T89": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "mixed_opening",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T88": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "tens_place",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T87": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "opening_credit",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T86": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "retain_chain",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T85": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "branch_odds",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T84": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "first_branch",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T83": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "stop",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T82": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "literal_split_hierarchy",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T81": {**MAIN, "lr": 1e-5, "prompt": "q21-check", "reward": "guided_split_hierarchy",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T80": {**MAIN, "lr": 1e-5, "prompt": "corrected_q21_pair", "reward": "worked_hierarchy",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30, "max_prompt_length": 512},
    "T79": {**MAIN, "lr": 1.5e-5, "prompt": "q21_onepass", "reward": "none",
            "steps": 0, "passes": 0, "sft_epochs": 2, "microbatch": 8, "accumulation": 1},
    "T78": {**MAIN, "lr": 1.5e-5, "prompt": "q21_onepass", "reward": "none",
            "steps": 0, "passes": 0, "sft_epochs": 2, "microbatch": 8, "accumulation": 1},
    "T77": {**MAIN, "lr": 1e-5, "prompt": "q21_equations_only", "reward": "prose_and_partial_products",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30},
    "T76": {**MAIN, "lr": 1e-5, "prompt": "relaxed_chains", "reward": "all_wrong_distance",
            "steps": 60, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 60},
    "T75": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "capped_error",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T74": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "capped_error",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T73": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "capped_error",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T72": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "uncertain_working_digits",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T71": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "failed_group_advantages",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T70": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "token_entropy_credit",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T69": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "history_baseline",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T68": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "conditional_miss_rank",
            "steps": 125, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 125},
    "T67": {**MAIN, "lr": 1e-5, "prompt": "relaxed_chains", "reward": "all_wrong_distance",
            "steps": 60, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 60},
    "T66": {**MAIN, "lr": 1e-5, "prompt": "relaxed_chains", "reward": "soft_gate_hierarchy",
            "steps": 30, "passes": 0, "sft_epochs": 0, "accumulation": 2, "save_every": 30},
    "T62": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "capped_error", "steps": 75, "passes": 0, "sft_epochs": 0},
    "T63": {**MAIN, "sft_epochs": 2, "prompt": "relaxed_chains", "reward": "hierarchy", "steps": 374},
    "T64": {**MAIN, "lr": 1.5e-5, "prompt": "relaxed_chains", "reward": "none", "steps": 0, "passes": 0, "sft_epochs": 2, "microbatch": 8, "accumulation": 1},
    "T59": {**MAIN, "lr": 1.5e-5, "prompt": "standard_equations", "reward": "none", "steps": 0,
            "passes": 0, "sft_epochs": 1, "microbatch": 8, "accumulation": 1},
    "T57": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "correctness", "steps": 75, "passes": 0},
    "T58": {**MAIN, "lr": 1e-5, "prompt": "chained_equations", "reward": "relaxed_final", "steps": 150, "save_every": 50, "passes": 0},
    "T56": {**MAIN, "lr": 1e-5, "prompt": "standard_equations", "reward": "strict_final", "steps": 150, "save_every": 50, "passes": 0},
    "T53": {**MAIN, "prompt": "split_multiplication", "passes": 0, "steps": 225, "save_every": 75},
    "T52": {**MAIN, "mlp_rank": 2, "prompt": "split_multiplication", "passes": 0, "steps": 225, "save_every": 75},
    "T50": {**MAIN, "prompt": "split_multiplication", "passes": 0, "steps": 225, "save_every": 75},
    "T51": {**MAIN, "prompt": "split_multiplication", "passes": 0, "steps": 225, "save_every": 75},
    "T49": {**MAIN, "prompt": "split_multiplication", "passes": 0, "steps": 300, "save_every": 100},
    "T48": {**MAIN, "prompt": "split_multiplication", "passes": 0, "steps": 150},
    "T00": {},
    "T01": {"rank": 4, "alpha": 8},
    "T02": {"steps": 900},
    "T03": {},  # The workflow supplies its own supervised adapter.
    "T04": {"rank": 4, "alpha": 8, "targets": ("q_proj", "k_proj", "v_proj", "o_proj")},
    "T05": {"alpha": 8},
    "T06": {"reward": "correctness"},
    "T07": {"reward": "length"},
    "T08": {"group_size": 8},
    "T09": {"temperature": 1.1},
    "T10": {"beta": 0.01},
    "T11": {"sampling": "curriculum", "steps": 900},
    "T12": {"sampling": "hard_weighted"},
    "T13": {"sampling": "mixed_reward"},
    "T14": {"lr": 1e-5},
    "T15": {"scheduler": "cosine"},
    "T16": {"accumulation": 8, "steps": 75},
    "T17": {"optimizer": "adafactor"},
    "T18": {"prompt": "without_example"},
    "T19": {"training_tokens": 96},
    "T20": {**MAIN, "passes": 0, "steps": 100},
    "T21": MAIN,
    "T35": {**MAIN, "prompt": "one_step_per_line"},
    **{task: {**MAIN, "prompt": "one_step_per_line"} for task in ("T40", "T41", "T42", "T60")},
    "T46": {**MAIN, "prompt": "one_step_per_line", "steps": 36, "lr": 5e-6, "save_every": 12},
    "T44": {**MAIN, "prompt": "one_step_per_line", "steps": 36, "lr": 5e-6, "save_every": 12},
    "T43": {**MAIN, "prompt": "one_step_per_line", "steps": 36, "lr": 5e-6, "save_every": 12},
    "T39": {**MAIN, "prompt": "one_step_per_line"},
    "T36": {**MAIN, "prompt": "one_step_per_line"},
    "T22": {**MAIN, "pool": "difficulty_filter"},  # T21's update count, split over two filtered stages.
    # Half of T00's LR at twice its alpha keeps T00's alpha x LR update size.
    "T23": {"rank": 1, "alpha": 32, "targets": ALL_LINEAR, "lr": 1e-5},
    "T24": {"rank": 4, "alpha": 16},
    "T25": MAIN,  # The workflow first fits this adapter by SFT on filtered self-samples.
    "T26": {**MAIN, "reward": "soft_length"},
    "T27": {"training_tokens": 128, "greedy_tokens": 128},
    "T28": {"sft_epochs": 2},
    "T29": {"group_size": 8},
    **{t: {"group_size": 8, "prompt": "one_step_per_line"} for t in ("T30", "T31", "T32")},
    # High-capacity heterogeneous LoRA (MLP r=2, attn r=1, 964,608 params) + split_examples + G=16.
    "T33": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "split_examples"},
    # Full 1,800-question two-stage focused GRPO (no 300-row development holdout withheld).
    "T34": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "split_examples", "pool": "full_difficulty_filter", "save_every": 0},
    # Clean re-verification of RFT + GRPO: step-preserving, 1:1 template-balanced SFT + matched main-line GRPO.
    "T37": {**MAIN, "prompt": "one_step_per_line"},
    # Dev-split two-stage focused GRPO with split_examples + 964,608-param MLP r=2 LoRA + G=16 + holdout selection.
    "T38": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "split_examples", "pool": "self_difficulty_filter"},
    # Expanded dev-split verified partial-product SFT (1,474 traces; 224 DD * DD - DD) + 964,608-param MLP r=2 LoRA + G=16 GRPO.
    "T45": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line"},
    # Clean final-answer-only full-1,800 SFT (1,792 traces; 292 DD * DD - DD; zero intermediate Python arithmetic) + 964,608-param MLP r=2 LoRA + 450-step G=16 GRPO.
    "T47": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # Focused GRPO continuation from T47 step-0450 (964,608 params, lr=1e-5, 100 updates, G=16, reference reward):
    # concentrates 5/8 slots per step on training IDs with <16/16 in T47 while anchoring full-distribution stability.
    "T54": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "passes": 0, "steps": 100,
            "lr": 1e-5, "save_every": 25},
    # T54's focused replay from the clean Level-2 T61 step-0450 (same schedule, rate and 100 updates).
    "T115": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "passes": 0, "steps": 100,
            "lr": 1e-5, "save_every": 25},
    # T115's focused replay from T116 seed 43, with unscaled advantages and a distance reward in all-wrong groups.
    "T119": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "passes": 0, "steps": 100,
            "lr": 1e-5, "save_every": 25, "scale_rewards": False, "reward": "wrong_group_distance"},
    # T115's focused replay from T124 step-0450, with the 1.0 / 0.0 correctness reward instead of the starter reward.
    "T127": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "passes": 0, "steps": 100,
            "lr": 1e-5, "save_every": 25, "reward": "correctness"},
    # T127's focused replay from T116 seed 43 step-0450 (T119's start, without T119's two GRPO changes).
    "T128": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "passes": 0, "steps": 100,
            "lr": 1e-5, "save_every": 25, "reward": "correctness"},
    # T47's recipe with finer multiplication and borrow steps in the SFT traces (964,608 params, 450 G=16 updates).
    "T55": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T47's recipe on T61's clean-lineage corpus (964,608 params, 450 G=16 updates, final step pre-registered).
    "T61": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T61's recipe on traces whose last DD * DD - DD subtraction is split into tens then ones.
    "T65": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T61's recipe with the last subtraction taken through the hundred (fill-in traces from T61).
    "T116": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T61's recipe with additions and subtractions in two-digit chunks (fill-in traces from T61).
    "T117": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T117 with a fixed set of lines, three SFT epochs as in T117 sft3 (fill-in traces from T61).
    "T118": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "sft_epochs": 3},
    # T116's recipe on T116's format filled in by T116 itself, with one more sampling round.
    "T120": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T61's recipe on T61's format recollected by T115, with the one-line product when the second factor ends in 0.
    "T121": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T61's recipe on traces whose last step follows the written product's hundreds digit (saved clean corpora).
    "T122": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T116's recipe on the union of the saved T116-format corpora (T122's corpus control).
    "T123": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all"},
    # T121's GRPO from T121's own saved SFT adapter, with unscaled advantages and the 1.0 / 0.0 correctness reward.
    "T124": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "scale_rewards": False, "reward": "correctness"},
    # T124's GRPO from T121's saved SFT for 200 updates of 6 multiply-subtract and 2 other questions each.
    "T129": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "passes": 0, "steps": 200,
            "scale_rewards": False, "reward": "correctness"},
    # T124's GRPO (unscaled, correctness reward) from T123's own saved SFT adapter (T116's lines, 298 questions).
    "T126": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "scale_rewards": False, "reward": "correctness"},
    # The last step by whether it borrows (saved clean corpora); two SFT epochs; T124's GRPO at temperature 0.85
    # (agy, node 4: at 0.7 on top of the unscaled binary reward too few groups would carry a gradient).
    "T125": {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
            "prompt": "one_step_per_line", "pool": "full_all", "sft_epochs": 2, "scale_rewards": False,
            "reward": "correctness", "temperature": 0.85},
}
# T130 runs T129's recipe at the end of its lineage rebuilt from T36 without Q11; one definition keeps them equal.
CHANGES["T130"] = CHANGES["T129"]
# Two SFT epochs on the script-written solutions, then 240 unscaled GRPO updates of 5 multiply-subtract, 1 `DD * D`,
# 1 `(DD - DD) * D` and 1 other question, rewarded by the matched prefix of the script's working (node 8, 12-11).
CHANGES["T131"] = {**MAIN, "mlp_rank": 2, "microbatch": 16, "accumulation": 8, "group_size": 16,
                   "prompt": "one_step_per_line", "pool": "full_all", "passes": 0, "steps": 240, "save_every": 60,
                   "sft_epochs": 2, "scale_rewards": False, "reward": "script_borrow_hundred"}
CHANGES["T132"] = {**CHANGES["T131"], "reward": "script_single_subtract"}
# T131's SFT, then a gentler GRPO (node 9, 12-12): T131's first 120 updates at 3e-5 without warm-up lowered the sampled
# training accuracy from about 98% to 84-93% before it recovered. A third of the rate after a 15-update linear warm-up,
# and 300 updates of 3 multiply-subtract and 1 of each other template, so no training question goes unseen.
CHANGES["T133"] = {**CHANGES["T131"], "lr": 1e-5, "warmup_steps": 15, "steps": 300}
# Node 10 (12-12): T133's GRPO on the carry-free solutions, rewarded against them. Of T131's and T133's wrong validation
# samples, 91% fall on 10 questions, mostly in the sum of the partial products and in the last addition after a
# borrow that was not needed.
CHANGES["T134"] = {**CHANGES["T133"], "reward": "script_carry_free"}
CHANGES["T135"] = {**CHANGES["T131"], "sft_epochs": 3}
CHANGES["T136"] = dict(CHANGES["T131"])
CHANGES["T137"] = dict(CHANGES["T135"])
TWO_STAGE_TASKS = tuple(task for task, change in CHANGES.items() if change.get("pool") in TWO_STAGE_POOLS)


def recipe(task, parameters=None):
    """Apply a notebook's numerical variations, and optionally a fixed prompt template, to the registered recipe."""
    settings = replace(Recipe(), **CHANGES[task])
    if parameters is None:
        return settings
    if not isinstance(parameters, dict):
        raise ValueError("PARAMETERS must be a dictionary of recipe fields and numeric values")
    for name, value in parameters.items():
        if name == "prompt":
            if value not in PROMPT_TEMPLATES:
                raise ValueError(f"Unknown prompt template {value!r}; choose from {PROMPT_TEMPLATES}")
            continue
        if name == "mlp_rank":
            if not any(target in MLP_TARGETS for target in settings.targets):
                raise ValueError("mlp_rank requires MLP target projections")
            if type(value) is not int or value < 1:
                raise ValueError(f"mlp_rank needs a positive integer, got {value!r}")
            continue
        default = getattr(settings, name, None)
        if type(default) not in (int, float) or type(value) not in (int, float):
            raise ValueError(f"Unknown or non-numeric experiment parameter: {name}")
        if type(default) is int and type(value) is not int:
            raise ValueError(f"{name} needs an integer")
        if not isfinite(value) or value < 0 or (value == 0 and name != "beta"):
            raise ValueError(f"Invalid value for {name}: {value}")
    if "steps" in parameters and settings.passes:
        raise ValueError("This recipe counts its updates in passes over the training pool; override passes")
    if settings.pool == "all" and {"passes", "save_every"} & parameters.keys():
        raise ValueError("passes and save_every apply only to holdout main-line recipes; override steps instead")
    if settings.pool == "full_difficulty_filter" and "save_every" in parameters:
        raise ValueError("Full-1,800 training has no development holdout for checkpoint selection; omit save_every")
    if "sft_epochs" in parameters and task not in RECIPE_SFT_EPOCHS:
        raise ValueError(f"Only {', '.join(RECIPE_SFT_EPOCHS)} take their SFT epoch count from the recipe")
    settings = replace(settings, **parameters)
    if settings.trainable_count > 1_000_000:
        raise ValueError("This LoRA configuration exceeds the course parameter budget")
    if max(settings.greedy_tokens, settings.training_tokens) > 128:
        raise ValueError("The course allows at most 128 generated tokens")
    batch = settings.microbatch * settings.accumulation
    if settings.group_size < 2 or batch % settings.group_size:
        raise ValueError("The effective GRPO batch must contain whole groups of at least two completions")
    if settings.sampling != "shuffled" and batch != 2 * settings.group_size:
        raise ValueError("The training-ID samplers choose two prompt groups per update")
    schedule_limit = {"curriculum": 900, "hard_weighted": 150}.get(settings.sampling)
    if schedule_limit is not None and settings.steps > schedule_limit:
        raise ValueError(f"This training-ID schedule covers at most {schedule_limit} updates")
    return settings


def fit_to_pool(settings, pool_size):
    """Convert passes into optimizer updates. TRL drops the last incomplete set of prompts in each pass."""
    if not settings.passes:
        return settings
    steps = settings.passes * (pool_size // settings.prompts_per_step)
    if steps < 1:
        raise ValueError(f"A pool of {pool_size} questions cannot fill one update")
    return replace(settings, steps=steps)


def stage_steps(settings, pool_size):
    """Split two-stage focused GRPO into a 25% warm-up stage and a 75% focused stage with the same total updates."""
    total = fit_to_pool(settings, pool_size).steps
    if total < 2:
        raise ValueError("Two-stage focused GRPO requires at least two optimizer updates")
    warm = max(1, total // 4)
    return [warm, total - warm]


CONTROLS = {"Q11": (), "T40": ("T39",), "T41": ("T39",), "T42": ("T39",), "T39": ("T35", "T39"), "T35": ("T35",), "T36": ("T35", "T36"), "Q09": (), "T30": ("Q09", "T30"), "T31": ("Q09", "T30"), "T32": ("Q09", "T30"), "T00": ("Q00",), "T04": ("T00", "T01"), "T11": ("T02",), "Q03": ("Q00",),
            "T20": (), "T21": ("Q03", "Q05", "T00"), "T22": ("T21",), "T25": ("T21",), "T26": ("T21",), "T28": ("T03",), "T29": ("T03",),
            "T33": ("T21",), "T34": ("T21", "T33"), "T37": ("T21", "T25", "T35"), "T38": ("T21", "T33"),
            "T45": ("T21", "T38"), "T47": ("T45",), "T54": ("T47",), "T55": ("T47",), "T60": ("T40", "T60"), "T61": ("T47", "T61"), "T65": ("T61", "T65"), "T115": ("T61", "T115"), "T116": ("T61", "T65", "T116"), "T117": ("T61", "T116", "T117"), "T118": ("T61", "T116", "T118"), "T119": ("T116", "T119"), "T120": ("T61", "T116", "T120"), "T121": ("T61", "T115", "T121"), "T122": ("T120", "T121", "T122"), "T123": ("T116", "T120", "T122", "T123"), "T124": ("T121", "T124"), "T125": ("T120", "T121", "T124", "T125"), "T126": ("T116", "T123", "T126"), "T127": ("T115", "T124", "T127"), "T128": ("T116", "T119", "T128"), "T129": ("T121", "T124", "T129"), "T130": ("T121", "T129", "T130"), "T131": ("T129", "T131", "T132"), "T132": ("T129", "T131", "T132"), "T133": ("T129", "T131", "T133"), "T134": ("T129", "T131", "T133", "T134"), "T135": ("T129", "T131", "T135"), "T136": ("T129", "T131", "T136"), "T137": ("T129", "T131", "T137")}


def controls_for(task):
    if task in CONTROLS:
        return CONTROLS[task]
    return ("T00",) if task in CHANGES else ()


# The six expression shapes of the course splits, each digit written as D. Used for accounting only.
TEMPLATES = ("DD + DD", "DD - DD", "DD * D", "DD + D * D", "(DD - DD) * D", "DD * DD - DD")
HOLDOUT_SEED = 2026
HOLDOUT_PER_TEMPLATE = 50


def template_of(expression):
    shape = re.sub(r"\d+", lambda match: "D" * len(match.group()), expression.strip())
    if shape not in TEMPLATES:
        raise ValueError(f"Unexpected expression shape {expression!r}")
    return shape



STEP_TASKS = ("T30", "T31", "T32")
MAIN_REWARD_ARMS = {"T35": ("reference", "binary", "units-digit"), "T36": ("order", "provided-label")}
STEP_ARMS = {"text-format": "text-format", "chain-reference": "chain-reference", "chain-structure": "chain-structure", "reference": "starter", "binary": "binary", "exact": "starter", "order": "order", "provided-label": "provided",
             "prefix-four": "prefix", "units-digit": "units"}


def first_operation(expression):
    """Read source operands and operation order. No numerical evaluation."""
    for pattern in (r"\d+ \+ (\d+ \* \d+)", r"\((\d+ - \d+)\) \* \d+", r"(\d+ \* \d+) - \d+"):
        match = re.fullmatch(pattern, expression)
        if match:
            return match[1]
    return None


def initial_equation(expression, completion):
    expected = first_operation(expression)
    if expected is None or not completion.strip():
        return None
    line = completion.lstrip().splitlines()[0].strip()
    normalized = line.translate(str.maketrans({"×": "*", "−": "-", "–": "-"}))
    match = re.fullmatch(r"(?:(?:step\s*1\s*[:.)]|1[.)])\s*)?\(?\s*(\d+)\s*([*+-])\s*(\d+)\s*\)?\s*=\s*([+-]?\d{1,6})", normalized, re.I)
    if not match:
        return None
    a, op, b, result = match.groups()
    if f"{a} {op} {b}" == expected or (op == "*" and f"{b} * {a}" == expected):
        return line, int(result)
    return None


def step_pool(rows, seed, pilot=False):
    supplied = {r["expression"]: int(r["answer"]) for r in rows if first_operation(r["expression"]) is None}
    rng = random.Random(seed)
    chosen = []
    for template, count in zip(TEMPLATES[3:], (15, 30, 15) if pilot else (50, 50, 50)):
        shaped = [r for r in rows if template_of(r["expression"]) == template]
        matched = [r["id"] for r in shaped if first_operation(r["expression"]) in supplied]
        others = [r["id"] for r in shaped if first_operation(r["expression"]) not in supplied]
        chosen.extend(matched + rng.sample(others, count - len(matched)))
    return set(chosen), supplied


def shaped_group(arm, expression, gold, texts, standalone, prefix_sampler=None):
    from reward import INVALID, parse_answer

    if arm == "text-format":
        from verbal_format import score_group
        return score_group(gold, texts)
    if arm in ("chain-reference", "chain-structure"):
        from chain_reward import score_group
        return score_group(arm, expression, gold, texts)
    predicted = [parse_answer(t) for t in texts]
    base = [1.0 if p == gold else 0.0 if p == INVALID else 0.1 for p in predicted]
    eligible_label = standalone.get(first_operation(expression))
    scores, events, probes = list(base), [], {}
    for i, text in enumerate(texts):
        eq = initial_equation(expression, text)
        verified = bool(eq and eligible_label is not None and eq[1] == eligible_label)
        if base[i] == 0.1:
            if arm == "binary":
                scores[i] = 0.0
            elif arm in ("order", "provided") and eq:
                scores[i] = 0.30 if arm == "provided" and verified else 0.15
            elif arm == "units" and first_operation(expression) is not None and 1.0 not in base:
                if (predicted[i] >= 0) == (gold >= 0) and abs(predicted[i]) % 10 == abs(gold) % 10:
                    scores[i] = 0.15
            elif arm == "prefix" and eq:
                if eq[0] not in probes:
                    probes[eq[0]] = prefix_sampler(eq[0])
                hits = sum(parse_answer(eq[0] + "\n" + s) == gold for s in probes[eq[0]])
                scores[i] += 0.20 * hits / len(probes[eq[0]])
        events.append({"completion": text, "order": bool(eq), "provided_value": verified,
                       "prediction": predicted[i], "base": base[i], "reward": scores[i]})
    return scores, {"draws": events, "prefix_continuations": probes}


def continuation_examples(rows, predictions, variant, seed):
    """Share 240 uniformly chosen training IDs. Vary only how the other 240 IDs are selected."""
    ids = [row["id"] for row in rows]
    if len(set(ids)) != 1800 or len(ids) != 1800 or list(predictions) != ids:
        raise ValueError("Expected greedy predictions in course training order")
    rng = random.Random(seed)
    shuffled = rng.sample(ids, len(ids))
    common = shuffled[:240]
    if variant == "uniform":
        extra = shuffled[240:480]
    elif variant == "mistakes":
        by_id = {row["id"]: row for row in rows}
        extra = []
        for shape in TEMPLATES[3:]:
            missed = [i for i in shuffled[240:] if template_of(by_id[i]["expression"]) == shape
                      and predictions[i] != int(by_id[i]["answer"])]
            if len(missed) < 80:
                raise ValueError(f"Need 80 distinct missed examples of {shape}; found {len(missed)}")
            extra.extend(missed[:80])
    else:
        raise ValueError(f"Unknown T29 arm {variant}")
    return {"shared_uniform": common, "arm_specific": extra}


def prompt_excluded_ids(template):
    """Training IDs whose expressions appear inside a fixed prompt template, excluded from training."""
    if template == "worked_example":
        return {WORKED_EXAMPLE["id"]}
    if template == "split_examples":
        return set(SPLIT_EXAMPLES["ids"])
    return set()


def training_pool(rows, template, *, include_holdout=False):
    """Main-line training IDs: outside the holdout (unless full-1,800), minus any prompt example rows."""
    excluded = prompt_excluded_ids(template)
    if not include_holdout:
        excluded |= set(holdout_ids(rows))
    return sorted(row["id"] for row in rows if row["id"] not in excluded)


def holdout_ids(rows):
    """Fixed stratified holdout: 50 training IDs per template that main-line runs never train on."""
    by_template = defaultdict(list)
    for row in rows:
        by_template[template_of(row["expression"])].append(row["id"])
    if len(rows) != 1800 or any(len(by_template[t]) != 300 for t in TEMPLATES):
        raise ValueError("The course training split must have 300 IDs per template")
    rng = random.Random(HOLDOUT_SEED)
    return sorted(key for t in TEMPLATES for key in rng.sample(sorted(by_template[t]), HOLDOUT_PER_TEMPLATE))


# Fixed prompt templates. None depends on the row ID or difficulty. Worked examples come from supplied
# training rows outside the holdout and are excluded from training whenever their template is used.
Q05_PROMPTS = ("starter", "without_example", "one_step_per_line", "worked_example",
                    "split_multiplication", "system_prompt", "split_examples", "standard_equations")
CONDITIONAL_PROMPT = "conditional_multiplication"
PROMPT_TEMPLATES = (*Q05_PROMPTS, CONDITIONAL_PROMPT)
CONDITIONAL_MULTIPLICATION = (
    "Calculate {expression}. Use standard order of operations. Show your calculation. "
    "You may use separate equation lines or a chain of equal expressions on one line. "
    "Finish every operation in the original expression before writing FINAL: followed "
    "by the integer answer on a separate line. "
    "When doing 2-digit multiplication (both factors have two digits), split the second factor into tens and ones. "
    "Multiply the first factor by the tens part and by the ones part. "
    "Add the two partial products before continuing with any remaining operations."
)
STEP_PROMPT = ("Calculate {expression}. Use standard order of operations. Write one operation per line, "
               "with no other text.{hint} The last line must be FINAL: followed by the integer answer.")
SPLIT_HINT = (" To multiply two two-digit numbers, split the second number into tens and ones, multiply "
              "by each part, then add the partial products.")
WORKED_EXAMPLE = {"id": "train_0000", "expression": "33 * 50 - 83", "answer": 1567,
                  "text": "Example: 33 * 50 - 83\n33 * 50 = 1650\n1650 - 83 = 1567\nFINAL: 1567"}
SPLIT_EXAMPLES = {
    "ids": ("train_0003", "train_0005"),
    "text": (
        "Example 1: 69 + 92\n"
        "69 + 92 = 161\n"
        "FINAL: 161\n\n"
        "Example 2: 76 * 92 - 36\n"
        "76 * 90 = 6840\n"
        "76 * 2 = 152\n"
        "6840 + 152 = 6992\n"
        "6992 - 36 = 6956\n"
        "FINAL: 6956"
    ),
}
MATH_SYSTEM = "You are a careful math assistant. Follow the requested format exactly."


def prompt_for(expression, template):
    if template == CONDITIONAL_PROMPT:
        return [{"role": "user", "content": CONDITIONAL_MULTIPLICATION.format(expression=expression)}]
    if template == "standard_equations":
        from standard_trace import messages
        return messages(expression)
    if template in ("starter", "without_example", "one_intermediate"):
        from reward import messages

        prompt = messages(expression)
        if template == "one_intermediate":
            prompt[-1]["content"] = prompt[-1]["content"].replace(
                "Show brief working if helpful.",
                "Write one intermediate calculation with its numerical result before the final answer.")
        if template == "without_example":
            suffix = " For example: FINAL: 42"
            if not prompt[-1]["content"].endswith(suffix):
                raise ValueError("Unexpected starter prompt for T18")
            prompt[-1]["content"] = prompt[-1]["content"].removesuffix(suffix)
        return prompt
    hint = SPLIT_HINT if template == "split_multiplication" else ""
    steps = STEP_PROMPT.format(expression=expression, hint=hint)
    if template in ("one_step_per_line", "split_multiplication"):
        return [{"role": "user", "content": steps}]
    if template == "worked_example":
        return [{"role": "user", "content": WORKED_EXAMPLE["text"] + "\n\n" + steps}]
    if template == "split_examples":
        return [{"role": "user", "content": SPLIT_EXAMPLES["text"] + "\n\n" + steps}]
    if template == "system_prompt":
        return [{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": steps}]
    raise ValueError(f"Unknown prompt template {template!r}")


def soft_length_penalty(length, start=96, end=128, size=0.1):
    """Zero up to `start` generated tokens, then rising linearly to `size` at `end`."""
    return size * min(end - start, max(0, length - start)) / (end - start)


def difficulty_pool(counts, seed, replay=0.12, unsolved=1.0, easy_threshold=0.75):
    """Offline difficulty filter over {train_id: (correct samples, samples)}.

    Downsample mastered questions (pass rate >= `easy_threshold`) to a `replay` share to prevent forgetting,
    keep every mixed question (0 < pass rate < `easy_threshold`), and keep `unsolved` (default 100%) of
    currently unsolved questions so hard templates like DD * DD - DD are never discarded.
    """
    if not (0.0 < easy_threshold <= 1.0 and 0.0 <= replay <= 1.0 and 0.0 <= unsolved <= 1.0):
        raise ValueError("Invalid difficulty_pool ratios")
    mastered = sorted(k for k, (c, n) in counts.items() if n > 0 and 0 <= c <= n and c / n >= easy_threshold)
    mixed = sorted(k for k, (c, n) in counts.items() if n > 0 and 0 < c <= n and c / n < easy_threshold)
    failed = sorted(k for k, (c, n) in counts.items() if n > 0 and c == 0)
    if len(mastered) + len(mixed) + len(failed) != len(counts):
        raise ValueError("Every pass rate needs at least one sample and at most one success per sample")
    rng = random.Random(seed)
    kept_mastered = rng.sample(mastered, round(replay * len(mastered)))
    kept_failed = rng.sample(failed, round(unsolved * len(failed)))
    pool = sorted(kept_mastered + mixed + kept_failed)
    return pool, {"questions": len(counts), "easy_threshold": easy_threshold,
                  "mastered": len(mastered), "mastered_kept": len(kept_mastered),
                  "mixed": len(mixed), "pass_rate_0": len(failed), "pass_rate_0_kept": len(kept_failed),
                  "pool": len(pool)}


def working_equations(text):
    """Count lines containing an explicit arithmetic equation (`a op b = result`)."""
    return len(re.findall(r"(?m)^\s*.*\d+\s*[+\-*×−–]\s*\d+.*=\s*[+-]?\d+", text))


def rft_examples(rows, completions, excluded, parse_answer, invalid, limit=128, per_question=2,
                 *, prefer_steps=True, balance_templates=False, seed=42):
    """Self-sampled SFT targets: the model's own finished completions whose parsed answer equals the label.

    For multi-operation expressions, `prefer_steps=True` prioritizes distinct completions with more explicit
    arithmetic equation lines before breaking ties by shorter token count, avoiding lucky one-line guesses.
    When `balance_templates=True`, downsamples overrepresented templates without duplication to the smallest
    non-empty template count so hard templates like `DD * DD - DD` are not drowned out.
    Skips `excluded` questions and questions without a correct completion; code never writes or computes traces.
    """
    rows = {row["id"]: row for row in rows}
    found = defaultdict(dict)
    for item in completions:
        key = item["id"]
        if key not in rows:
            raise ValueError(f"Sample for an unknown training ID {key}")
        if key in excluded or not item["finished"] or item["tokens"] > limit:
            continue
        predicted = parse_answer(item["completion"])
        if predicted == invalid or predicted != int(rows[key]["answer"]):
            continue
        text = item["completion"]
        found[key][text] = min(found[key].get(text, item["tokens"]), item["tokens"])
    examples = []
    for key in sorted(found):
        multi_op = prefer_steps and template_of(rows[key]["expression"]) in TEMPLATES[3:]
        rank_key = ((lambda pair: (-working_equations(pair[0]), pair[1], pair[0]))
                    if multi_op else (lambda pair: (pair[1], pair[0])))
        for text, tokens in sorted(found[key].items(), key=rank_key)[:per_question]:
            examples.append({"id": key, "expression": rows[key]["expression"], "completion": text,
                             "tokens": tokens})
    if balance_templates and examples:
        by_template = {t: [] for t in TEMPLATES}
        for item in examples:
            by_template[template_of(item["expression"])].append(item)
        nonempty = [len(items) for items in by_template.values() if items]
        cap = min(nonempty)
        rng = random.Random(seed)
        balanced = []
        for t in TEMPLATES:
            items = by_template[t]
            balanced.extend(rng.sample(items, cap) if len(items) > cap else items)
        examples = sorted(balanced, key=lambda item: (item["id"], item["completion"]))
    table = {t: {"questions": 0, "with_example": 0, "examples": 0} for t in TEMPLATES}
    for key, row in rows.items():
        if key not in excluded:
            table[template_of(row["expression"])]["questions"] += 1
    seen_ids = set()
    for item in examples:
        shape = template_of(item["expression"])
        table[shape]["examples"] += 1
        if item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            table[shape]["with_example"] += 1
    return examples, table


class TrainingGroups:
    """Track the IDs actually scored. Only E replaces the standard TRL sampler's prompts."""

    def __init__(self, rows, settings, seed):
        self.settings = settings
        self.step_arm = None
        self.records = []
        self.mixed = set()
        self.latest_pool_draw = None
        self.rng = random.Random(seed)
        self.ids = [row["train_id"] for row in rows]
        self.by_id = {row["train_id"]: row for row in rows}
        self.order = []
        if settings.sampling in ("curriculum", "hard_weighted"):
            levels = [[r["train_id"] for r in rows if r["difficulty"] == level]
                      for level in ("easy", "medium", "hard")]
            if any(len(ids) != 600 for ids in levels):
                raise ValueError("The course training split must have 600 IDs per difficulty")
            for ids in levels:
                self.rng.shuffle(ids)
            if settings.sampling == "curriculum":
                cuts = (450, 300, 150)
                first = [x for ids, n in zip(levels, cuts) for x in ids[:n]]
                last = [x for ids, n in zip(levels, cuts) for x in ids[n:]]
                self.rng.shuffle(first)
                self.rng.shuffle(last)
                self.order = first + last
            else:
                self.order = levels[0][:75] + levels[1][:75] + levels[2][:150]
                self.rng.shuffle(self.order)

    def next_inputs(self, step):
        if self.settings.sampling == "mixed_reward":
            first = self.rng.choice(self.ids)
            self.latest_pool_draw = bool(self.mixed)
            second = self.rng.choice(sorted(self.mixed) if self.mixed else self.ids)
            ids = [first, second]
        else:
            ids = self.order[2 * step:2 * step + 2]
            if len(ids) != 2:
                raise ValueError(f"No scheduled training pair at update {step + 1}")
        return [self.by_id[key] for key in ids for _ in range(self.settings.group_size)]

    def score(self, completions, completion_ids, answer, train_id, **kwargs):
        from reward import INVALID, parse_answer

        group = self.settings.group_size
        predictions = [parse_answer(c[0]["content"] if isinstance(c, list) else c) for c in completions]
        lengths = [len(x) for x in completion_ids]  # TRL supplies generated, unpadded IDs.
        correct = [p != INVALID and p == int(gold) for p, gold in zip(predictions, answer, strict=True)]
        scores = []
        for pred, ok, length in zip(predictions, correct, lengths, strict=True):
            value = float(ok)
            if not ok and pred != INVALID and self.settings.reward != "correctness":
                value = 0.1
            if self.settings.reward == "length":
                value -= 0.1 * min(16, max(0, length - 48)) / 16
            elif self.settings.reward == "soft_length":
                # Only answers with a parsed final line lose reward. A truncated completion stays at 0.
                value = max(0.0, value - soft_length_penalty(length))
            scores.append(value)
        if len(scores) != len(train_id) or len(scores) % group:
            raise ValueError("Incomplete GRPO prompt group")
        for start in range(0, len(scores), group):
            end = start + group
            key = train_id[start]
            if any(other != key for other in train_id[start:end]):
                raise ValueError("A GRPO group contains different training IDs")
            evidence = {}
            if self.step_arm:
                expression = self.by_id[key]["expression"]
                texts = [c[0]["content"] if isinstance(c, list) else c for c in completions[start:end]]
                def probe(prefix):
                    return self.prefix_sampler(expression, prefix, len(self.records))
                scored, evidence = shaped_group(self.step_arm, expression, int(answer[start]), texts,
                                                self.standalone, probe)
                scores[start:end] = scored
                if self.settings.reward == "correctness" and self.step_arm == STEP_ARMS["reference"]:
                    # The reference arm's shaping gives a parsed wrong answer 0.1; correctness keeps 1.0 / 0.0, so
                    # an all-wrong group with one unparsed draw no longer rewards its wrong answers (T124).
                    scores[start:end] = [float(ok) for ok in correct[start:end]]
            if self.settings.reward in SCRIPT_REWARDS:
                # Every draw is scored against the script's solution of its training question (script_traces.py).
                from script_traces import EXACT_REWARD, reward as script_reward
                fmt = SCRIPT_REWARDS[self.settings.reward]
                expression = self.by_id[key]["expression"]
                texts = [c[0]["content"] if isinstance(c, list) else c for c in completions[start:end]]
                scores[start:end] = [script_reward(expression, text, answer[start], fmt) for text in texts]
                # Draws with the right answer written exactly as the script writes it (reward 1.0).
                evidence["script_exact"] = sum(score == EXACT_REWARD for score in scores[start:end])
            if self.settings.reward == "wrong_group_distance" and not any(correct[start:end]):
                # Only a group with no correct draw: a parsed answer earns 0.1 scaled by its closeness to the
                # train.csv label (0 at 500 or more away), so the group has a gradient yet stays below any correct
                # draw. Groups with a correct draw keep the final-answer reward.
                gold = int(answer[start])
                for i in range(start, end):
                    if predictions[i] != INVALID:
                        scores[i] = 0.1 * (1 - min(abs(predictions[i] - gold), 500) / 500)
            if evidence.get("draws"):  # Record the reward actually returned to TRL for each draw.
                for i, draw in enumerate(evidence["draws"]):
                    draw["reward"] = scores[start + i]
            varied = len(set(scores[start:end])) > 1
            self.mixed.discard(key)
            if varied:
                self.mixed.add(key)
            self.records.append({
                "train_id": key, "difficulty": self.by_id[key]["difficulty"],
                "correct": sum(correct[start:end]), "invalid": predictions[start:end].count(INVALID),
                "mixed_reward": varied, "generated_tokens": sum(lengths[start:end]),
                **evidence, "pool_draw": self.latest_pool_draw if start == group else None,
                "mixed_pool_size_after_group": len(self.mixed),
            })
        return scores

    def summary(self):
        groups = len(self.records)
        mixed = sum(r["mixed_reward"] for r in self.records)
        return {
            "prompt_groups": groups,
            "distinct_training_ids": len({r["train_id"] for r in self.records}),
            "groups_by_difficulty": dict(Counter(r["difficulty"] for r in self.records)),
            "mixed_reward_groups": mixed,
            "mixed_reward_fraction": mixed / groups if groups else None,
            "groups_with_correct_answer": sum(r["correct"] > 0 for r in self.records),
            "sampled_completions": len(self.records) * self.settings.group_size,
            "generated_tokens": sum(r["generated_tokens"] for r in self.records),
        }
