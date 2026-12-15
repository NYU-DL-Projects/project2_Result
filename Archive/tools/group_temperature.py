"""Choose a fixed-budget set of training rollouts for hotter exploration."""
from collections import Counter
from contextlib import contextmanager
import json
from random import Random

ARMS = ("ordinary", "random_hot", "hard_hot")
BASE_TEMP = 1.0
HOT_TEMP = 1.4
HOT_COUNT = 64
GROUP = 8
QUESTIONS_PER_UPDATE = 4


def prior_hits(records, labels, is_target, parse_answer):
    """Read only the terminal predictions from the prior training trajectory."""
    seen = set()
    hits = {}
    for record in records:
        question = record["expression"]
        if question not in labels or question in seen or len(record["texts"]) != GROUP:
            raise ValueError("Prior rollouts differ from the registered training pool")
        seen.add(question)
        if is_target(question):
            hits[question] = sum(parse_answer(text) == labels[question] for text in record["texts"])
    if seen != set(labels) or len(hits) != 250:
        raise ValueError("Expected one prior group per training question")
    return hits


def make_schedule(questions, target_successes, seed):
    """Return common four-question batches and the two matched intervention sets."""
    rng = Random(seed)
    texts = sorted(questions)
    targets = sorted(target_successes)
    if len(texts) != 500 or len(set(texts)) != 500 or len(targets) != 250 or not set(targets).issubset(texts):
        raise ValueError("Expected 250 targets and 250 anchors")
    if any(type(v) is not int or not 0 <= v <= GROUP for v in target_successes.values()):
        raise ValueError("Each prior target group must have eight terminal outcomes")
    rng.shuffle(targets)
    difficult = set(sorted(targets, key=target_successes.get)[:HOT_COUNT])

    def batches(rows):
        return [rows[i:i + QUESTIONS_PER_UPDATE] for i in range(0, len(rows), QUESTIONS_PER_UPDATE)]

    hard = [q for q in targets if q in difficult]
    other = [q for q in targets if q not in difficult]
    anchors = [q for q in texts if q not in target_successes]
    rng.shuffle(anchors)
    # The last two targets are paired with two anchors and stay at 1.0 in every arm.
    full_targets = batches(hard) + batches(other[:-2])
    placebo = set(q for batch in rng.sample(full_targets, HOT_COUNT // QUESTIONS_PER_UPDATE) for q in batch)
    anchor_batches = batches(anchors[:-2])
    first = anchor_batches.pop()
    rest = full_targets + anchor_batches + [other[-2:] + anchors[-2:]]
    rng.shuffle(rest)
    schedule = [first, *rest]
    if (len(schedule) != 125 or any(len(batch) != 4 for batch in schedule)
            or Counter(q for batch in schedule for q in batch) != Counter(texts)):
        raise ValueError("Incorrect training coverage")
    for heated in (difficult, placebo):
        if len(heated) != HOT_COUNT or any(0 < len(set(batch) & heated) < 4 for batch in schedule):
            raise ValueError("An update spans multiple temperatures")
    return schedule, dict(ordinary=set(), random_hot=placebo, hard_hot=difficult)


@contextmanager
def temperatures(trainer, value):
    old = trainer.temperature
    generation_old = trainer.generation_config.temperature
    trainer.temperature = value
    trainer.generation_config.temperature = value
    try:
        yield
    finally:
        trainer.temperature = old
        trainer.generation_config.temperature = generation_old


def scheduled_temperature(arm, schedule, heated, path):
    import torch
    if arm not in ARMS or len(heated) != (0 if arm == "ordinary" else HOT_COUNT):
        raise ValueError("Incorrect temperature assignment")

    def write(event, update, value, **fields):
        with path.open("a") as stream:
            item = dict(event=event, update=update, temperature=value, **fields)
            stream.write(json.dumps(item, separators=(",", ":")) + "\n")

    def wrap(parent):
        class TemperatureTrainer(parent):
            def _get_train_sampler(self, dataset=None):
                # train_dataset was ordered by make_schedule. Keep TRL's usual G8 repetitions.
                original = self.shuffle_dataset
                self.shuffle_dataset = False
                try:
                    return super()._get_train_sampler(dataset)
                finally:
                    self.shuffle_dataset = original

            def _generate_and_score_completions(self, inputs):
                if self.accelerator.num_processes != 1 or self.use_vllm or self.beta != 0:
                    raise ValueError("Expected one Hugging Face generation device and zero KL")
                step = self.state.global_step
                texts = schedule[step]
                if [r["expression"] for r in inputs] != [q for q in texts for _ in range(GROUP)]:
                    raise ValueError("Actual questions differ from the frozen sampling schedule")
                statuses = {q in heated for q in texts}
                if len(statuses) != 1:
                    raise ValueError("Inconsistent temperature for a rollout batch")
                value = HOT_TEMP if statuses.pop() else BASE_TEMP
                with temperatures(self, value):
                    batch = super()._generate_and_score_completions(inputs)
                    write("rollout", step + 1, self.generation_config.temperature, expressions=texts)
                # TRL shuffles every tensor with its matching completion before microbatching.
                ids = batch["completion_ids"]
                batch["temperature_tenths"] = torch.full(
                    (len(ids),), round(value * 10), dtype=torch.long, device=ids.device
                )
                return batch

            def _compute_loss(self, model, inputs):
                levels = inputs["temperature_tenths"].unique().tolist()
                if len(levels) != 1 or levels[0] not in (10, 14):
                    raise ValueError("A gradient microbatch lost its behavior temperature")
                with temperatures(self, levels[0] / 10):
                    loss = super()._compute_loss(model, inputs)
                    write("gradient", self.state.global_step + 1, self.temperature, rows=len(inputs["temperature_tenths"]))
                    return loss
        return TemperatureTrainer
    return wrap
