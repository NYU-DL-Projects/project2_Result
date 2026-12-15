"""T82. Continue the T81 premium adapter using matched G8 runs with and without literal operand credit."""
from datetime import datetime, timezone
from functools import partial
from random import Random
import gc
import json
from pathlib import Path
from types import SimpleNamespace

from ending_zero_policy import guided_trainer
from group_recipes import allocate_run, template_of
from group_workflow import drive_results, read_rows, split_rows, write_json
from layout_sampling import read_records
from partial_pilot import evaluate_records
from guided_split_grpo import split_reward
from literal_split import literal_reward
from q21_grpo import TRAIN_SEED, STEPS
from soft_gate_pilot import BASE_REVISION, HARD, adapter_hashes, train
from suffix_sampling import experiment_prompt, holdout_scores

PARENT = "12-07-00-47_D_grpo-reward-sampling-T81-fromT67-guided-split-check-link"
SOURCE = "guided-premium/step-0030"
WEIGHT = "8d6570375027909f95b0bc7441804a976026e84aec16cc1d96363c2078ec7a42"
FEATURE = "literal-split"
ARMS = ("t81-control", "literal-digits")
QUESTION_SEED = 8201


def training_rows(kit, previous_panel):
    train = read_rows(kit / "train.csv")
    hold = split_rows(kit, "holdout")
    previous = set(previous_panel["train"])
    excluded = {r["expression"] for r in train if r["id"] in previous}
    excluded.update(r["expression"] for r in hold + split_rows(kit, "validation"))
    pool = sorted((r for r in train if template_of(r["expression"]) == HARD and r["expression"] not in excluded),
                  key=lambda r: r["expression"])
    if len({r["expression"] for r in pool}) != len(pool) or [r["id"] for r in hold] != previous_panel["holdout"]:
        raise ValueError("Unexpected training pool or development questions")
    return Random(QUESTION_SEED).sample(pool, 120), hold


def run(kit):
    import baseline
    import group_model
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("T82 requires one NVIDIA L4")
    root = drive_results()
    cfg = root / "configs"
    prior = json.loads((cfg / PARENT / "run.json").read_bytes())
    source = root / "checkpoints" / PARENT / SOURCE
    hashes = adapter_hashes(source)
    prompt = experiment_prompt("{expression}", "q21-check")[0]["content"]
    if (prior["run_id"] != PARENT or prior["stage"] != "complete" or prior["prompt"] != prompt
            or prior["base_revision"] != BASE_REVISION or hashes != prior["fit"]["guided-premium"]["hashes"]
            or hashes["adapter_model.safetensors"] != WEIGHT):
        raise ValueError("Unexpected T81 premium endpoint or prompt")
    rows, hold = training_rows(kit, json.loads((cfg / PARENT / "questions.json").read_bytes()))
    panel = dict(train=[r["id"] for r in rows], holdout=[r["id"] for r in hold])
    hard = [r for r in hold if template_of(r["expression"]) == HARD]
    if len(hard) != 50 or len(hold) != 300:
        raise ValueError("Holdout dimensions changed")
    model = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    baseline.MODEL = group_model.MODEL = model
    tok = AutoTokenizer.from_pretrained(model)
    messages = partial(experiment_prompt, change="q21-check")
    longest = max(len(tok.apply_chat_template(messages(r["expression"]), tokenize=True, add_generation_prompt=True)) for r in rows)
    if longest != prior["max_train_prompt_tokens"] or longest > 512:
        raise ValueError("Unexpected training prompt lengths")
    if any(cfg.glob("*_D_grpo-reward-sampling-T82-fromT81-literal-split/run.json")):
        raise FileExistsError("T82 already has a run")
    dest = allocate_run(cfg, "D_grpo-reward-sampling", "T82", "T81", notebook_feature=FEATURE)
    rid = dest.name
    log = root / "logs" / rid
    log.mkdir(parents=True, exist_ok=False)
    write_json(dest / "questions.json", panel)
    s = dict(run_id=rid, parent=PARENT, source=SOURCE, source_hashes=hashes, parent_training_prompt=prior["prompt"],
             prompt=prompt, reference=PARENT, question_seed=QUESTION_SEED, gpu=torch.cuda.get_device_name(),
             base_revision=BASE_REVISION, max_train_prompt_tokens=longest, max_prompt_length=512, max_new_tokens=128,
             train_seed=TRAIN_SEED, steps=STEPS, group_size=8, temperature=1, beta=0, learning_rate=1e-5,
             train_guidance="Q24 FirstProduct(force_zero=True), support-normalized likelihood on prefix",
             decoding="unconstrained single-pass greedy", worked_reward=1.1, linked_premium=1.4,
             literal_wrong_tiers=[0.05,0.21,0.24,0.27,0.30], fit={}, metrics={}, target={})

    def report(stage, **fields):
        s.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(dest / "run.json", s)
        print(rid, stage, fields, flush=True)

    report("starting")
    try:
        for arm in ARMS:
            target = root / "checkpoints" / rid / arm / "step-0030"
            if adapter_hashes(source) != hashes:
                raise RuntimeError("T81 checkpoint changed")
            def progress(stage, **fields):
                report(arm + " " + stage, **fields)
            progress("training", groups_generated=0)
            s["fit"][arm] = train(source, target, rows, log / (arm + ".jsonl"), progress, 1.1,
                                  updates=STEPS, render_prompt=messages, train_seed=TRAIN_SEED, max_prompt_length=512,
                                  trainer_wrapper=guided_trainer, reward_fn=literal_reward if arm == "literal-digits" else split_reward)
            gc.collect()
            torch.cuda.empty_cache()
            report(arm + " greedy")
            path = root / "evaluations/holdout" / rid / arm / "predictions.csv"
            args = SimpleNamespace(kit=kit, adapter=target, split="holdout", prompt="q21-check",
                                   output=path, dtype="bf16", max_new_tokens=128)
            group_model.predict(args, rows=hold, render_prompt=experiment_prompt)
            records = read_records(path.with_suffix(".jsonl"))
            s["metrics"][arm] = holdout_scores(hold, records)
            hard_ids = {r["id"] for r in hard}
            s["target"][arm] = evaluate_records(hard, [r for r in records if r["id"] in hard_ids])
            gc.collect()
            torch.cuda.empty_cache()
            report(arm + " scored")
        if adapter_hashes(source) != hashes:
            raise RuntimeError("Frozen checkpoint changed")
        report("complete")
    except Exception as e:
        report("failed", error=repr(e))
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
