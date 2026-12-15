"""Matched T80 GRPO with the two final corrected Q21 prompts."""
from datetime import datetime, timezone
from functools import partial
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from group_recipes import allocate_run, template_of
from group_workflow import drive_results, read_rows, split_rows, write_json
from layout_sampling import read_records
from partial_pilot import evaluate_records
from soft_gate_pilot import BASE_REVISION, HARD, adapter_hashes, train
from split_trial import ARM, PARENT, SOURCE, T66, WEIGHT, eligible_questions
from suffix_sampling import experiment_prompt, holdout_scores

REFERENCES = {
    "relaxed-q21": "12-06-22-13_D_grpo-reward-sampling-Q24-fromT67-first-suffix-free-q21",
    "q21-check": "12-06-23-56_D_grpo-reward-sampling-Q24-fromT67-first-suffix-q21-check",
}
QUESTION_SEED = 7701
TRAIN_SEED = 211
STEPS = 30


def run(kit):
    import baseline
    import group_model
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("T80 requires one NVIDIA L4")
    root = drive_results()
    cfg = root / "configs"
    source = root / "checkpoints" / PARENT / SOURCE
    hashes = adapter_hashes(source)
    previous = json.loads((cfg / PARENT / "run.json").read_bytes())
    if previous["stage"] != "complete" or hashes != previous["fit"][ARM]["hashes"] or hashes["adapter_model.safetensors"] != WEIGHT:
        raise ValueError("T67 step-60 weights differ")
    exclusions = json.loads((cfg / T66 / "questions.json").read_bytes())["excluded"]
    parent_ids = set(json.loads((cfg / PARENT / "questions.json").read_bytes())["train"])
    eligible = eligible_questions(read_rows(kit / "train.csv"), exclusions)
    chosen = Random(QUESTION_SEED).sample([r for r in eligible if r["id"] not in parent_ids], 4 * STEPS)
    hold = split_rows(kit, "holdout")
    hard = [r for r in hold if template_of(r["expression"]) == HARD]
    ids = [r["id"] for r in hold]
    train_expr = {r["expression"] for r in chosen}
    if len(train_expr) != 120 or len(hard) != 50 or train_expr & {r["expression"] for r in hold + split_rows(kit, "validation")}:
        raise ValueError("Training and evaluation panels differ from the protocol")
    prompts = {arm: experiment_prompt("{expression}", arm)[0]["content"] for arm in REFERENCES}
    for arm, rid in REFERENCES.items():
        ref = json.loads((cfg / rid / "run.json").read_bytes())
        if (ref["stage"] != "complete" or ref["base_revision"] != BASE_REVISION or ref["source_hashes"] != hashes
                or ref["prompt"] != prompts[arm] or json.loads((cfg / rid / "questions.json").read_bytes())["holdout"] != ids):
            raise ValueError("Frozen reference differs for " + arm)
    model = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    baseline.MODEL = group_model.MODEL = model
    tok = AutoTokenizer.from_pretrained(model)
    train_prompt_lengths = {arm: max(len(tok.apply_chat_template(experiment_prompt(r["expression"], arm),
                                                 tokenize=True, add_generation_prompt=True)) for r in chosen) for arm in REFERENCES}
    if max(train_prompt_lengths.values()) > 512:
        raise ValueError("Training would truncate the prompt")
    if any(cfg.glob("*_D_grpo-reward-sampling-T80-fromT67-q21-hierarchy/run.json")):
        raise FileExistsError("T80 already has a run on Drive")
    dest = allocate_run(cfg, "D_grpo-reward-sampling", "T80", "T67", notebook_feature="q21-hierarchy")
    rid = dest.name
    logs = root / "logs" / rid
    logs.mkdir(parents=True, exist_ok=False)
    write_json(dest / "questions.json", dict(train=[r["id"] for r in chosen], holdout=ids))
    state = dict(run_id=rid, parent=PARENT, source=SOURCE, source_hashes=hashes, base_revision=BASE_REVISION,
                 gpu=torch.cuda.get_device_name(), references=REFERENCES, prompts=prompts, max_train_prompt_tokens=train_prompt_lengths,
                 max_prompt_length=512, max_new_tokens=128, steps=STEPS, group_size=8, seed=TRAIN_SEED, question_seed=QUESTION_SEED,
                 temperature=1.0, lr=1e-5, beta=0.0, reward="soft_gate_pilot.hierarchy(correct_work_reward=1.1)",
                 fit={}, metrics={}, target={})

    def report(stage, **fields):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(dest / "run.json", state)
        print(rid, stage, fields, flush=True)

    report("starting")
    try:
        for arm in REFERENCES:
            target = root / "checkpoints" / rid / arm / "step-0030"
            if adapter_hashes(source) != hashes:
                raise RuntimeError("Source changed")
            def progress(stage, **fields):
                report(arm + " " + stage, **fields)
            progress("training", groups_generated=0)
            state["fit"][arm] = train(source, target, chosen, logs / (arm + ".jsonl"), progress, 1.1,
                                      updates=STEPS, train_seed=TRAIN_SEED, max_prompt_length=512,
                                      render_prompt=partial(experiment_prompt, change=arm))
            gc.collect()
            torch.cuda.empty_cache()
            report(arm + " greedy")
            path = root / "evaluations/holdout" / rid / arm / "predictions.csv"
            args = SimpleNamespace(kit=kit, adapter=target, split="holdout", prompt=arm, output=path,
                                   dtype="bf16", max_new_tokens=128)
            group_model.predict(args, rows=hold, render_prompt=experiment_prompt)
            records = read_records(path.with_suffix(".jsonl"))
            state["metrics"][arm] = holdout_scores(hold, records)
            target_ids = {r["id"] for r in hard}
            state["target"][arm] = evaluate_records(hard, [r for r in records if r["id"] in target_ids])
            gc.collect()
            torch.cuda.empty_cache()
            report(arm + " scored")
        if adapter_hashes(source) != hashes:
            raise RuntimeError("Frozen source changed")
        report("complete")
    except Exception as error:
        report("failed", error=repr(error))
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
