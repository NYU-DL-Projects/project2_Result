"""T66: short outcome-first G8 pilot from the T64 soft-gate warm-up."""
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import re
from pathlib import Path
from random import Random
from time import monotonic
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from chained_equations import NORMALIZE, relaxed_trace
from fresh_hierarchy import FINAL_MARKER, messages, relevant_equation, working_tier
from group_recipes import allocate_run, recipe, template_of, training_pool
from group_workflow import drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer

HARD = "DD * DD - DD"
SOFT = "12-06-03-28_C_sft-grpo-T64-fromT63-matched-warmup-soft-gate"
CONTROL = "12-06-02-32_C_sft-grpo-T64-fromT63-matched-warmup-final-placement"
PARENTS = {"soft-gate": SOFT, "final-placement": CONTROL}
WEIGHTS = {"soft-gate": "08ef3ba9a2799e1ccba3e4b5194d3b00c62673283b16bcaed224d23a7360b986",
           "final-placement": "92aa8e459c122eb088bee3c2397d29c63e4930edfa02d557899666087dd2cb29"}
G = 8
UPDATES = 30
QUESTIONS_PER_UPDATE = 4
SAMPLE_SEED = 6601
FEATURE = "soft-pilot"
BONUS_CHANGE = "worked-bonus"
ORIGINAL_RUN = "12-06-04-03_D_grpo-reward-sampling-T66-fromT64-soft-pilot"
INLINE_EQUATION = re.compile(r"(?<!\d)([+-]?\d+)\s*([*+-])\s*([+-]?\d+)\s*=\s*([+-]?\d+)(?!\d)")
METRICS = ("exact", "worked_exact", "worked", "parsed", "missing")


def equation_steps(lines):
    return sum(line.translate(NORMALIZE).count("=") for line in lines
               if relaxed_trace(line + "\nFINAL: 0"))


def measure(text, gold):
    pred = parse_answer(text)
    parsed = pred != INVALID
    steps = equation_steps(text.strip().splitlines()[:-1]) if parsed else 0
    worked = parsed and 1 <= steps <= 4
    exact = parsed and pred == gold
    return dict(exact=exact, worked_exact=worked and exact, worked=worked, parsed=parsed,
                missing=not bool(FINAL_MARKER.search(text)))


def visible_work(expression, text):
    """Count equation steps including inline math, and identify a literal multiply–subtract link."""
    pred = parse_answer(text)
    if pred == INVALID:
        return False, False
    count = 0
    tokens = []
    for line in text.strip().splitlines()[:-1]:
        normalized = line.translate(NORMALIZE).replace("–", "-").replace(r"\times", "*").replace(r"\cdot", "*")
        matches = INLINE_EQUATION.findall(normalized)
        count += max(equation_steps([normalized]), len(matches))
        tokens.extend(matches)
    left, right, subtrahend = re.fullmatch(r"(\d+) \* (\d+) - (\d+)", expression).groups()
    written_products = set()
    linked = False
    for a, op, b, result in tokens:
        if op == "*" and (a, b) in ((left, right), (right, left)):
            written_products.add(result)
        if op == "-" and a in written_products and b == subtrahend and result == str(pred):
            linked = True
    return 1 <= count <= 4, linked


def hierarchy(expression, text, gold, correct_work_reward=1.0):
    pred = parse_answer(text)
    if pred == INVALID:
        lines = text.strip().splitlines()
        return 0.05 if lines and not FINAL_MARKER.search(text) and relevant_equation(expression, lines[-1]) else 0.0
    if pred == gold:
        if correct_work_reward != 1.0 and 1 <= equation_steps(text.strip().splitlines()[:-1]) <= 4:
            return correct_work_reward
        return 1.0
    steps = equation_steps(text.strip().splitlines()[:-1])
    if not steps:
        return 0.10
    if steps > 4:
        return 0.15
    structural = working_tier(expression, text)
    if structural >= 0.4:
        return 0.30
    return 0.25 if structural >= 0.3 else 0.20


def select_rows(rows, allowed, excluded):
    pool = sorted((row for row in rows if row["id"] in allowed and row["id"] not in excluded
                   and template_of(row["expression"]) == HARD), key=lambda r: r["expression"])
    if len({r["expression"] for r in pool}) != len(pool):
        raise ValueError("Duplicate expressions in eligible pool")
    return Random(SAMPLE_SEED).sample(pool, UPDATES * QUESTIONS_PER_UPDATE)


def train(source, endpoint, rows, log, report, correct_work_reward=1.0, *,
          updates=UPDATES, group_rewards=None, render_prompt=messages, final_rewards=None, group_offsets=None, train_seed=SEED, trainer_wrapper=None, max_prompt_length=256, reward_fn=hierarchy):
    import torch
    from datasets import Dataset
    from group_model import build_adapter, full_chunks, load_model, save_adapter
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    if group_rewards is not None and final_rewards is not None:
        raise ValueError("Choose one group reward policy")
    set_seed(train_seed)
    base, tok = load_model()
    model, count = build_adapter(base, recipe("T35"), source)
    model.config.use_cache = False
    labels = {r["expression"]: int(r["answer"]) for r in rows}
    seen = set()
    items = []
    for row in rows:
        items.append(dict(prompt=render_prompt(row["expression"]), expression=row["expression"]))
    batch_log = []

    def reward(completions, expression, **kwargs):
        if len(expression) != G * QUESTIONS_PER_UPDATE or len(completions) != len(expression):
            raise ValueError("Unexpected generation batch")
        batch_log.clear()
        values = []
        for i in range(0, len(expression), G):
            q = expression[i]
            if expression[i:i + G] != [q] * G or q in seen:
                raise ValueError("Mixed or repeated training group")
            seen.add(q)
            texts = [c[0]["content"] for c in completions[i:i + G]]
            predictions = [parse_answer(t) for t in texts]
            if final_rewards is None:
                rewards = [reward_fn(q, t, labels[q], correct_work_reward) for t in texts]
                if group_rewards is not None:
                    rewards = group_rewards(q, predictions, labels[q], rewards)
            else:
                rewards = final_rewards(q, predictions, labels[q])
            hits = sum(value == labels[q] for value in predictions)
            record = dict(expression=q, texts=texts, rewards=rewards,
                          group_weight=1.0 if 0 < hits < G else 0.25)
            if group_offsets is not None:
                record["advantage_offsets"] = group_offsets(q, predictions, labels[q])
            batch_log.append(record)
            values.extend(rewards)
        return values

    class PilotTrainer(full_chunks(GRPOTrainer, train_seed)):
        def _generate_and_score_completions(self, inputs):
            result = super()._generate_and_score_completions(inputs)
            adv = result["advantages"]
            raw = adv.new_tensor([r["rewards"] for r in batch_log])
            reference = (raw - raw.mean(1, keepdim=True)) / (raw.std(1, keepdim=True) + 1e-4)
            if not torch.allclose(adv, reference.flatten(), atol=2e-5, rtol=2e-5):
                raise RuntimeError("Unexpected group normalization")
            scale = adv.new_tensor([r["group_weight"] for r in batch_log]).repeat_interleave(G)
            if group_offsets is not None:
                offsets = adv.new_tensor([r["advantage_offsets"] for r in batch_log])
                if offsets.shape != raw.shape or not torch.isfinite(offsets).all():
                    raise ValueError("Invalid within-group advantage offsets")
                adv = adv + offsets.flatten()
            result["advantages"] = adv * scale
            update = self.state.global_step + 1
            with log.open("a") as stream:
                for record in batch_log:
                    stream.write(json.dumps(dict(update=update, **record)) + "\n")
            if update % 5 == 0:
                report("training", groups_generated=len(seen))
            return result

    args = GRPOConfig(**dict(common_args(), seed=train_seed, data_seed=train_seed, output_dir="/content/t66-trainer"),
                      per_device_train_batch_size=16, gradient_accumulation_steps=2, max_steps=updates,
                      num_generations=G, learning_rate=1e-5, lr_scheduler_type="linear", optim="adamw_torch",
                      temperature=1.0, top_p=1.0, top_k=None, beta=0.0, max_prompt_length=max_prompt_length,
                      max_completion_length=128, loss_type="bnpo", epsilon_high=0.28, scale_rewards=True,
                      mask_truncated_completions=False, num_iterations=1, use_vllm=False, remove_unused_columns=False)
    trainer_type = trainer_wrapper(PilotTrainer) if trainer_wrapper else PilotTrainer
    trainer = trainer_type(model=model, args=args, processing_class=tok, reward_funcs=reward,
                           train_dataset=Dataset.from_list(items))
    start = monotonic()
    trainer.train()
    if trainer.state.global_step != updates or seen != set(labels) or count != 549888:
        raise RuntimeError("Incomplete pilot or wrong adapter")
    save_adapter(model, tok, endpoint)
    return dict(seconds=monotonic()-start, parameters=count, updates=updates, hashes=adapter_hashes(endpoint))


def run(kit, change=""):
    import baseline
    import torch
    from group_model import predict
    from huggingface_hub import snapshot_download
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Select the existing L4")
    baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION, local_files_only=True)
    if change not in ("", BONUS_CHANGE):
        raise ValueError(f"Unknown T66 change: {change}")
    correct_work_reward = 1.1 if change == BONUS_CHANGE else 1.0
    root = drive_results()
    configs = root / "configs"
    source = {arm: root / "checkpoints" / rid / arm for arm, rid in PARENTS.items()}
    for arm, rid in PARENTS.items():
        parent = json.loads((configs / rid / "run.json").read_text())
        hashes = adapter_hashes(source[arm])
        if parent["stage"] != "complete" or parent["base_revision"] != BASE_REVISION or hashes != parent["fit"][arm]["hashes"] or hashes["adapter_model.safetensors"] != WEIGHTS[arm]:
            raise ValueError("Wrong T64 checkpoint")
    rows = read_rows(kit / "train.csv")
    hold = [r for r in split_rows(kit, "holdout") if template_of(r["expression"]) == HARD]
    allowed = set(training_pool(rows, "standard"))
    def config(rid, name):
        return json.loads((configs / rid / name).read_text())
    parent_split = config(SOFT,"questions.json")
    excluded = set(config(SOFT,"structure.json"))
    if (len(excluded) != 63 or config(SOFT,"structure.json") != config(CONTROL,"structure.json")
            or parent_split != config(CONTROL,"questions.json") or allowed != set(parent_split["training"])
            or len(hold) != 50 or [r["id"] for r in hold] != parent_split["probe"]):
        raise ValueError("Unexpected T64 split or trace examples")
    selected = select_rows(rows, allowed, excluded)
    hold_expr = {r["expression"] for r in split_rows(kit, "holdout")}
    if any(r["expression"] in hold_expr for r in selected):
        raise ValueError("Holdout overlaps training")
    questions = dict(train=[r["id"] for r in selected], probe=[r["id"] for r in hold], excluded=sorted(excluded))
    if change and (config(ORIGINAL_RUN, "run.json")["stage"] != "complete" or
                   config(ORIGINAL_RUN, "questions.json") != questions):
        raise ValueError("Original T66 comparison or split mismatch")
    suffix = f"-{change}" if change else ""
    stem = f"*_D_grpo-reward-sampling-T66-fromT64-{FEATURE}{suffix}"
    if any(configs.glob(stem + "/run.json")) or any(configs.glob(stem + "-r[0-9]*/run.json")):
        raise FileExistsError("Inspect the existing T66 run for this variant before retrying")
    cfg = allocate_run(configs, "D_grpo-reward-sampling", "T66", "T64", change, notebook_feature=FEATURE)
    rid = cfg.name
    Path("/content/t66-run-id.txt").write_text(rid)
    log_dir = root/"logs"/rid
    log_dir.mkdir(parents=True)
    write_json(cfg/"questions.json", questions)
    state = dict(run_id=rid, gpu=torch.cuda.get_device_name(), parents=PARENTS, parent_weights=WEIGHTS,
                 base_revision=BASE_REVISION, seed=SEED, selection_seed=SAMPLE_SEED, group_size=G,
                 steps=UPDATES, questions_per_update=QUESTIONS_PER_UPDATE, learning_rate=1e-5, beta=0,
                 max_new_tokens=128, outcome_uniform_group_weight=0.25, metrics={})
    state.update(change=change, correct_work_reward=correct_work_reward, comparison_run=ORIGINAL_RUN if change else None)
    def report(stage, **fields):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
        write_json(cfg/"run.json",state)
        print(rid,stage,flush=True)
    def evaluate(arm, adapter):
        report("greedy " + arm)
        path = root/"evaluations"/"holdout"/rid/arm/"predictions.csv"
        predict(SimpleNamespace(dtype="auto", kit=kit, adapter=adapter, split="holdout", prompt="standard", output=path,
                                max_new_tokens=128), rows=hold, render_prompt=messages)
        records = [json.loads(l) for l in path.with_suffix(".jsonl").read_text().splitlines()]
        totals = Counter()
        for row, item in zip(hold,records,strict=True):
            if row["id"] != item["id"] or parse_answer(item["completion"]) != item["prediction"]:
                raise ValueError("Greedy evaluation rows differ")
            metrics = measure(item["completion"], int(row["answer"]))
            visible, linked = visible_work(row["expression"], item["completion"])
            totals.update(metrics)
            totals.update(visible_exact=visible and metrics["exact"], linked_exact=linked and metrics["exact"])
        state["metrics"][arm]=dict(totals)
        gc.collect()
        torch.cuda.empty_cache()
    for arm in ("final-placement","soft-gate"):
        evaluate(arm, source[arm])
    report("training",groups_generated=0)
    endpoint = root/"checkpoints"/rid/"step-0030"
    state["fit"] = train(source["soft-gate"], endpoint, selected, log_dir/"groups.jsonl", report, correct_work_reward)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate("step-0030",endpoint)
    report("complete")
    return state


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]), *sys.argv[2:])
