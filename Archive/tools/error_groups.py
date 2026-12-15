"""Matched T67 continuation. Labels are used only to score final answers."""
from collections import Counter
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import soft_gate_pilot as pilot
from group_recipes import TEMPLATES, allocate_run, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import INVALID

PARENT = "12-06-04-19_D_grpo-reward-sampling-T66-fromT64-soft-pilot-worked-bonus"
SOURCE = "step-0030"
WEIGHT_HASH = "41c04a3a8fe03e9743614f6e0daecdc277cacf3fa47d8811f5787cfa0ed99ea5"
STEPS = 60
SELECTION_SEED = 6701
ARMS = ("control", "distance")


def distance_reward(expression, predictions, gold, base_rewards):
    if template_of(expression) != pilot.HARD or gold in predictions:
        return base_rewards
    return [-1.0 if value == INVALID else -min(abs(value - gold), 100) / 100 for value in predictions]


def choose_questions(rows, excluded):
    allowed = set(training_pool(rows, "standard")) - set(excluded)
    by_template = {t: [] for t in TEMPLATES}
    for row in rows:
        if row["id"] in allowed:
            by_template[template_of(row["expression"])].append(row)
    rng = Random(SELECTION_SEED)
    selected = []
    for name, bucket in by_template.items():
        selected.extend(rng.sample(sorted(bucket, key=lambda r: r["expression"]), 120 if name == pilot.HARD else 24))
    rng.shuffle(selected)
    if len({r["expression"] for r in selected}) != 4 * STEPS:
        raise ValueError("Duplicate or missing training expressions")
    return selected


def select_endpoint(holdout):
    def score(name):
        metrics = holdout[name]
        return metrics["all"]["correct"], metrics["templates"][pilot.HARD]["correct"]
    return max(("parent", *ARMS), key=score)


def run(kit):
    import baseline
    import torch
    from group_model import predict
    from huggingface_hub import snapshot_download

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Select the existing L4")
    baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=pilot.BASE_REVISION, local_files_only=True)
    root = drive_results()
    configs = root / "configs"
    parent = json.loads((configs / PARENT / "run.json").read_bytes())
    source = root / "checkpoints" / PARENT / SOURCE
    hashes = pilot.adapter_hashes(source)
    if parent["stage"] != "complete" or parent["fit"]["hashes"] != hashes or hashes["adapter_model.safetensors"] != WEIGHT_HASH:
        raise ValueError("Starting checkpoint differs")
    previous = json.loads((configs / PARENT / "questions.json").read_bytes())
    rows = read_rows(kit / "train.csv")
    excluded = set(previous["excluded"]) | set(previous["train"])
    selected = choose_questions(rows, excluded)
    hold = split_rows(kit, "holdout")
    if {r["expression"] for r in selected} & {r["expression"] for r in hold}:
        raise ValueError("Training includes a holdout question")
    if any(configs.glob("*_D_grpo-reward-sampling-T67-fromT66-error-groups*/run.json")):
        raise FileExistsError("Inspect the saved T67 run before retrying")
    cfg = allocate_run(configs, "D_grpo-reward-sampling", "T67", "T66", notebook_feature="error-groups")
    rid = cfg.name
    Path("/content/t67-run-id.txt").write_text(rid)
    logs = root / "logs" / rid
    logs.mkdir(parents=True)
    write_json(cfg/"questions.json", dict(train=[r["id"] for r in selected], excluded=sorted(excluded),
                                         holdout=[r["id"] for r in hold]))
    state = dict(run_id=rid, gpu=torch.cuda.get_device_name(), parent=PARENT, source=SOURCE,
                 source_hashes=hashes, base_revision=pilot.BASE_REVISION, train_seed=42, selection_seed=SELECTION_SEED,
                 group_size=8, steps_per_arm=STEPS, learning_rate=1e-5, beta=0.0, max_new_tokens=128,
                 selected_template_counts=dict(Counter(template_of(r["expression"]) for r in selected)),
                 fit={}, metrics={"holdout": {}, "validation": {}})
    def report(stage, **fields):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(cfg/"run.json", state)
        print(rid, stage, fields, flush=True)

    def adapter(arm):
        return source if arm == "parent" else root/"checkpoints"/rid/arm/"step-0060"

    def evaluate(split, arm):
        report(f"evaluating {split} {arm}")
        path = root/"evaluations"/split/rid/arm/"predictions.csv"
        predict(SimpleNamespace(kit=kit, split=split, adapter=adapter(arm), dtype="auto", prompt="standard",
                                output=path, max_new_tokens=128), render_prompt=pilot.messages)
        state["metrics"][split][arm] = audit_predictions(kit, split, path)
        report(f"scored {split} {arm}")
        gc.collect()
        torch.cuda.empty_cache()

    try:
        evaluate("holdout", "parent")
        for arm in ARMS:
            def progress(stage, **fields):
                report(f"{arm} {stage}", **fields)
            progress("training", groups_generated=0)
            if pilot.adapter_hashes(source) != hashes:
                raise RuntimeError("Parent adapter changed")
            state["fit"][arm] = pilot.train(source, adapter(arm), selected, logs/f"{arm}.jsonl", progress, 1.1,
                                            updates=STEPS, group_rewards=distance_reward if arm == "distance" else None)
            gc.collect()
            torch.cuda.empty_cache()
            evaluate("holdout", arm)
        state["selected"] = select_endpoint(state["metrics"]["holdout"])
        evaluate("validation", state["selected"])
        report("complete")
    except Exception as error:
        report("failed", error=repr(error))
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
