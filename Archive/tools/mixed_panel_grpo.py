"""Matched unguided GRPO continuations of a verified adapter on six training templates."""
from datetime import datetime, timezone
from functools import partial
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from group_recipes import TEMPLATES, allocate_run, template_of
from group_workflow import drive_results, read_rows, split_rows, write_json
from layout_sampling import read_records
from partial_pilot import evaluate_records
from soft_gate_pilot import BASE_REVISION, adapter_hashes, train
from suffix_sampling import experiment_prompt, holdout_scores


def training_panel(kit, counts, seed, exclude_expressions=(), *, hard_priority=(), priority_count=0, anchor_priority=()):
    hold = split_rows(kit, "holdout")
    excluded = {r["expression"] for r in hold + split_rows(kit, "validation")}
    excluded.update(exclude_expressions)
    pools = {shape: {} for shape in TEMPLATES}
    for row in read_rows(kit / "train.csv"):
        q = row["expression"]
        if q not in excluded:
            pools[template_of(q)].setdefault(q, row)
    anchors = set(anchor_priority)
    eligible_anchors = set().union(*(pools[shape].keys() for shape in TEMPLATES[:-1]))
    if not anchors <= eligible_anchors:
        raise ValueError("Historical anchors must be eligible non-hard training expressions")
    rng = Random(seed)
    rows = []
    for shape, count in zip(TEMPLATES, counts, strict=True):
        pool = pools[shape]
        if shape == TEMPLATES[-1] and priority_count:
            priority = set(hard_priority) & pool.keys()
            if not 0 < priority_count <= min(count, len(priority)):
                raise ValueError("Insufficient eligible historical training expressions")
            keys = rng.sample(sorted(priority), priority_count)
            keys += rng.sample(sorted(pool.keys() - priority), count - priority_count)
        elif anchors and (preferred := sorted(anchors & pool.keys())):
            if len(preferred) > count:
                raise ValueError("Panel allocation must include all registered anchors")
            keys = preferred + rng.sample(sorted(pool.keys() - set(preferred)), count-len(preferred))
        else:
            keys = rng.sample(sorted(pool), count)
        rows.extend(pools[shape][key] for key in keys)
    rng.shuffle(rows)
    return rows, hold


def run_pair(kit, *, task, parent_task, feature, parent, arm, weight, rewards,
             counts, panel_seed, train_seed, protocol, trainer_wrapper=None, train_guidance="none",
             audited_trainer=None, reward_screen=None, retention_run=None, trainers_by_arm=None,
             hard_priority=(), priority_count=0, anchor_priority=(), make_batches=None, scheduled_runner=None, endpoint_probe=None,
             exclude_parent_training=False):
    import baseline
    import group_model
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError(f"{task} requires one NVIDIA L4")
    root = drive_results()
    cfg = root / "configs"
    prior = json.loads((cfg / parent / "run.json").read_bytes())
    source = f"{arm}/step-{prior['fit'][arm]['updates']:04d}"
    adapter = root / "checkpoints" / parent / source
    hashes = adapter_hashes(adapter)
    messages = partial(experiment_prompt, change="q21-check")
    prompt = messages("{expression}")[0]["content"]
    if (prior["stage"] != "complete" or prior["run_id"] != parent or prior["prompt"] != prompt
            or prior["base_revision"] != BASE_REVISION or hashes != prior["fit"][arm]["hashes"]
            or hashes["adapter_model.safetensors"] != weight):
        raise ValueError("Parent checkpoint, prompt or model revision changed")
    retention_rows = []
    if retention_run:
        reference = json.loads((cfg / retention_run / "run.json").read_bytes())
        inherited = prior.get("retention_run") == retention_run and arm in prior.get("retention", {})
        if reference["prompt"] != prompt or (reference["source_hashes"] != hashes and not inherited):
            raise ValueError("Expected the source checkpoint or its existing matched retention panel")
        groups = (root / "logs" / retention_run / "frozen-screen.jsonl").read_text().splitlines()
        expressions = [json.loads(line)["expression"] for line in groups]
        pool = {r["expression"]: r for r in read_rows(kit / "train.csv")}
        if len(expressions) != 16 or len(set(expressions)) != 16:
            raise ValueError("Expected 16 distinct frozen retention expressions")
        retention_rows = [pool[q] for q in expressions]
    previous_panel = json.loads((cfg / parent / "questions.json").read_bytes())
    excluded = {r["expression"] for r in retention_rows}
    if exclude_parent_training:
        parent_ids = set(previous_panel["train"])
        parent_rows = [r for r in read_rows(kit / "train.csv") if r["id"] in parent_ids]
        if len(parent_rows) != len(parent_ids):
            raise ValueError("Could not resolve every parent training expression")
        excluded.update(r["expression"] for r in parent_rows)
    rows, hold = training_panel(kit, counts, panel_seed, excluded,
                                hard_priority=hard_priority, priority_count=priority_count, anchor_priority=anchor_priority)
    panel = dict(train=[r["id"] for r in rows], holdout=[r["id"] for r in hold])
    if len(rows) % 4 or len(set(panel["train"])) != len(rows) or panel["holdout"] != previous_panel["holdout"]:
        raise ValueError("Invalid matched panel")
    batches = make_batches(rows) if make_batches is not None else None
    if (batches is None) != (scheduled_runner is None):
        raise ValueError("A scheduled training plan requires its registered runner")
    fit = partial(scheduled_runner, scheduled_questions=batches) if scheduled_runner else train
    steps = len(batches) if batches is not None else len(rows) // 4
    if batches is not None:
        ids = {r["expression"]: r["id"] for r in rows}
        panel["optimizer_groups"] = [[ids[q] for q in qs] for qs in batches]
    if any(cfg.glob(f"*_D_grpo-reward-sampling-{task}-from{parent_task}-{feature}/run.json")):
        raise FileExistsError(f"{task} already has a run")
    model = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    baseline.MODEL = group_model.MODEL = model
    tok = AutoTokenizer.from_pretrained(model)
    longest = max(len(tok.apply_chat_template(messages(r["expression"]), tokenize=True, add_generation_prompt=True))
                  for r in rows + hold)
    if longest > 512:
        raise ValueError("Prompt would be truncated")
    dest = allocate_run(cfg, "D_grpo-reward-sampling", task, parent_task, notebook_feature=feature)
    rid = dest.name
    log = root / "logs" / rid
    log.mkdir(parents=True, exist_ok=False)
    write_json(dest / "questions.json", panel)
    s = dict(run_id=rid, parent=parent, source=source, source_hashes=hashes, prompt=prompt,
             parent_training_prompt=prior["prompt"], gpu="NVIDIA L4", base_revision=BASE_REVISION,
             question_seed=panel_seed, train_seed=train_seed, counts=dict(zip(TEMPLATES, counts)),
             arms=list(rewards), steps=steps, group_size=8, temperature=1, beta=0, learning_rate=1e-5,
             max_prompt_length=512, longest_prompt=longest, max_new_tokens=128, train_guidance=train_guidance,
             decoding="unconstrained single-pass greedy", protocol=protocol, fit={}, metrics={}, target={})

    if priority_count:
        s["historical_panel"] = dict(priority_count=priority_count, candidates=len(hard_priority))
    if retention_run:
        s.update(retention_run=retention_run, retention={})

    def report(stage, **fields):
        s.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(dest / "run.json", s)
        print(rid, stage, fields, flush=True)

    report("starting")
    try:
        if reward_screen is not None:
            report("frozen reward screen")
            s["reward_screen"] = reward_screen(adapter, rows, messages, rewards, log)
            gc.collect()
            torch.cuda.empty_cache()
            if not s["reward_screen"]["passed"]:
                report("screened-out")
                return
        if endpoint_probe is not None:
            report("measuring source token choices")
            s["token_probe"] = {"parent":endpoint_probe(adapter,rows,messages)}
            gc.collect()
            torch.cuda.empty_cache()
        hard = [r for r in hold if template_of(r["expression"]) == TEMPLATES[-1]]
        hard_ids = {r["id"] for r in hard}
        for name, reward_fn in rewards.items():
            if adapter_hashes(adapter) != hashes:
                raise ValueError("Source checkpoint changed")
            target = root / "checkpoints" / rid / name / f"step-{steps:04d}"
            def progress(stage, **fields):
                report(name + " " + stage, **fields)
            progress("training", groups_generated=0)
            sampling_stats = {}
            factory = trainers_by_arm[name] if trainers_by_arm is not None else audited_trainer
            wrapper = factory(sampling_stats) if factory is not None else trainer_wrapper
            s["fit"][name] = fit(adapter, target, rows, log / (name + ".jsonl"), progress, 1.1,
                                   updates=steps, render_prompt=messages, train_seed=train_seed,
                                   max_prompt_length=512, reward_fn=reward_fn, trainer_wrapper=wrapper)
            if factory is not None:
                s["fit"][name]["branch_sampling"] = sampling_stats
            gc.collect()
            torch.cuda.empty_cache()
            progress("greedy")
            path = root / "evaluations/holdout" / rid / name / "predictions.csv"
            args = SimpleNamespace(kit=kit, adapter=target, split="holdout", prompt="q21-check",
                                   output=path, dtype="bf16", max_new_tokens=128)
            group_model.predict(args, rows=hold, render_prompt=experiment_prompt)
            records = read_records(path.with_suffix(".jsonl"))
            s["metrics"][name] = holdout_scores(hold, records)
            s["target"][name] = evaluate_records(hard, [r for r in records if r["id"] in hard_ids])
            gc.collect()
            torch.cuda.empty_cache()
            if retention_rows:
                from odds_screen import sample_groups
                progress("retention")
                s["retention"][name] = sample_groups(target, retention_rows, messages, rewards,
                                                      log / (name + "-retention.jsonl"))
                gc.collect()
                torch.cuda.empty_cache()
            if endpoint_probe is not None:
                progress("measuring token choices")
                s["token_probe"][name] = endpoint_probe(target,rows,messages)
                gc.collect()
                torch.cuda.empty_cache()
            progress("scored")
        if adapter_hashes(adapter) != hashes:
            raise RuntimeError("Source changed during run")
        report("complete")
    except Exception as exc:
        report("failed", error=repr(exc))
        raise
