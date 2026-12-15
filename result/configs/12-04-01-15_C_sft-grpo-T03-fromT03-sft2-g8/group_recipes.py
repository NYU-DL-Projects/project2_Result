"""Task settings and training-only sampling policies shared by the experiment notebooks."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite
import random
import re
from zoneinfo import ZoneInfo


GROUPS = {
    "A": ("Q00", "T00", "T02", "T14", "T15", "T16", "T17"),
    "B": ("T01", "T04", "T05"),
    "C": ("T03", "Q02"),
    "D": ("T06", "T07", "T08", "T09", "T10"),
    "E": ("T11", "T12", "T13"),
    "F": ("T18", "T19", "Q01", "Q03"),
}

GROUP_NAMES = {"A": "A_baseline-optimization", "B": "B_lora-allocation", "C": "C_sft-grpo",
               "D": "D_grpo-reward-sampling", "E": "E_training-curriculum", "F": "F_prompt-generation"}
DESCRIPTIONS = {
    "Q00": "frozen-greedy", "T00": "grpo-r8", "T01": "qv-r4-a8", "T02": "grpo-900",
    "T03": "sft1-grpo150", "T04": "qkvo-r4-a8", "T05": "qv-r8-a8", "T06": "binary-reward",
    "T07": "length-penalty", "T08": "eight-completions", "T09": "temp-1p1", "T10": "kl-0p01",
    "T11": "easy-first-900", "T12": "hard-weighted", "T13": "mixed-reward-pool",
    "T14": "lr-1e-5", "T15": "cosine", "T16": "accum8-75", "T17": "adafactor",
    "T18": "no-numeric-example", "T19": "rollout-96", "Q02": "sft-only", "Q03": "one-intermediate-step", "Q01": "greedy-test",
}


def preceding_task(task, source_task=None):
    if source_task:
        return source_task
    if task in ("Q01", "Q02", "Q03"):
        raise ValueError(f"Choose a source run for {task}")
    if task in ("T00", "Q00"):
        return task
    return {"T04": "T01", "T11": "T02"}.get(task, "T00")


def allocate_run(configs, group_name, task, parent, description, started=None):
    """Reserve the exact ID before writing any artifacts. A retry in the same minute gets -r2, -r3, …"""
    if (not re.fullmatch(r"[A-Z]_[a-z0-9]+(?:-[a-z0-9]+)*", group_name)
            or not all(re.fullmatch(r"[TQ][0-9]{2,}", item) for item in (task, parent))
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", description)):
        raise ValueError("Invalid group, task, predecessor or feature in the run name")
    zone = ZoneInfo("America/New_York")
    stamp = (started or datetime.now(zone)).astimezone(zone).strftime("%m-%d-%H-%M")
    prefix = f"{stamp}_{group_name}-{task}-from{parent}-{description}"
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

    @property
    def trainable_count(self):
        widths = {"q_proj": 1792, "k_proj": 1024, "v_proj": 1024, "o_proj": 1792}
        return 24 * self.rank * sum(widths[target] for target in self.targets)


CHANGES = {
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
}


def recipe(task, parameters=None):
    """Apply a notebook's numerical variations to the registered experiment recipe."""
    settings = replace(Recipe(), **CHANGES[task])
    if parameters is None:
        return settings
    if not isinstance(parameters, dict):
        raise ValueError("PARAMETERS must be a dictionary of recipe fields and numeric values")
    for name, value in parameters.items():
        default = getattr(settings, name, None)
        if type(default) not in (int, float) or type(value) not in (int, float):
            raise ValueError(f"Unknown or non-numeric experiment parameter: {name}")
        if type(default) is int and type(value) is not int:
            raise ValueError(f"{name} needs an integer")
        if not isfinite(value) or value < 0 or (value == 0 and name != "beta"):
            raise ValueError(f"Invalid value for {name}: {value}")
    if "sft_epochs" in parameters and task != "T03":
        raise ValueError("Only T03 has a supervised stage")
    settings = replace(settings, **parameters)
    if settings.trainable_count > 1_000_000:
        raise ValueError("This LoRA configuration exceeds the course parameter budget")
    batch = settings.microbatch * settings.accumulation
    if settings.group_size < 2 or batch % settings.group_size:
        raise ValueError("The effective GRPO batch must contain whole groups of at least two completions")
    if settings.sampling != "shuffled" and batch != 2 * settings.group_size:
        raise ValueError("The training-ID samplers choose two prompt groups per update")
    schedule_limit = {"curriculum": 900, "hard_weighted": 150}.get(settings.sampling)
    if schedule_limit is not None and settings.steps > schedule_limit:
        raise ValueError(f"This training-ID schedule covers at most {schedule_limit} updates")
    return settings


def controls_for(task):
    if task == "T00":
        return ("Q00",)
    if task == "T04":
        return ("T00", "T01")
    if task == "T11":
        return ("T02",)
    return ("T00",) if task in CHANGES else ()


def prompt_for(expression, template):
    from reward import messages

    prompt = messages(expression)
    if template == "without_example":
        suffix = " For example: FINAL: 42"
        if not prompt[-1]["content"].endswith(suffix):
            raise ValueError("Unexpected starter prompt for T18")
        prompt[-1]["content"] = prompt[-1]["content"].removesuffix(suffix)
    elif template == "one_intermediate":
        prompt[-1]["content"] = prompt[-1]["content"].replace(
            "Show brief working if helpful.",
            "Write one intermediate calculation with its numerical result before the final answer.")
    elif template != "starter":
        raise ValueError(f"Unknown prompt template {template!r}")
    return prompt


class TrainingGroups:
    """Track the IDs actually scored. Only E replaces the standard TRL sampler's prompts."""

    def __init__(self, rows, settings, seed):
        self.settings = settings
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
            scores.append(value)
        if len(scores) != len(train_id) or len(scores) % group:
            raise ValueError("Incomplete GRPO prompt group")
        for start in range(0, len(scores), group):
            end = start + group
            key = train_id[start]
            if any(other != key for other in train_id[start:end]):
                raise ValueError("A GRPO group contains different training IDs")
            varied = len(set(scores[start:end])) > 1
            self.mixed.discard(key)
            if varied:
                self.mixed.add(key)
            self.records.append({
                "train_id": key, "difficulty": self.by_id[key]["difficulty"],
                "correct": sum(correct[start:end]), "invalid": predictions[start:end].count(INVALID),
                "mixed_reward": varied, "generated_tokens": sum(lengths[start:end]),
                "pool_draw": self.latest_pool_draw if start == group else None,
                "mixed_pool_size_after_group": len(self.mixed),
            })
        return scores

    def summary(self):
        return {
            "prompt_groups": len(self.records),
            "distinct_training_ids": len({r["train_id"] for r in self.records}),
            "groups_by_difficulty": dict(Counter(r["difficulty"] for r in self.records)),
            "mixed_reward_groups": sum(r["mixed_reward"] for r in self.records),
            "groups_with_correct_answer": sum(r["correct"] > 0 for r in self.records),
            "sampled_completions": len(self.records) * self.settings.group_size,
            "generated_tokens": sum(r["generated_tokens"] for r in self.records),
        }
