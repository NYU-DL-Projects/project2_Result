"""T50. Continue T48 with the supplied final labels and output-format rewards."""
from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from group_recipes import TEMPLATES, allocate_run, prompt_for, recipe, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, write_json

PARENT = "12-04-23-31_C_sft-grpo-T48-fromT35-chain"
SETTINGS = recipe("T50")
STEPS = (75, 150, 225)


def make_schedule(rows):
    """Four distinct hard-template IDs and four distinct other IDs per optimizer update."""
    rng = Random(SEED)
    def cycle(ids):
        ids = sorted(ids)
        while True:
            rng.shuffle(ids)
            yield from ids

    hard_ids, other_ids = [], []
    for row in rows:
        pool = hard_ids if template_of(row["expression"]) == TEMPLATES[-1] else other_ids
        pool.append(row["id"])
    if min(len(hard_ids), len(other_ids)) < 4:
        raise ValueError("Each training pool must contain at least four distinct questions")
    groups = (cycle(hard_ids), cycle(other_ids))
    schedule = []
    for _ in range(SETTINGS.steps):
        current = []
        for source in groups:
            selected = []
            while len(selected) < 4:
                key = next(source)
                if key not in selected:
                    selected.append(key)
            current.extend(selected)
        rng.shuffle(current)
        schedule.append(current)
    return schedule


def select_step(metrics):
    def key(step):
        m = metrics[str(step)]
        return m["all"]["correct"], m["templates"][TEMPLATES[-1]]["correct"], -step
    return max(STEPS, key=key)


def run(kit):
    import baseline
    import torch
    from huggingface_hub import snapshot_download
    from transformers import TrainerCallback, set_seed
    from group_model import build_adapter, grpo_trainer, load_model, predict, save_adapter

    if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("T50 requires one NVIDIA L4")
    root = drive_results()
    origin = json.loads((root / "configs" / PARENT / "run.json").read_bytes())
    if origin["run_id"] != PARENT or origin["stage"] != "completed both arms":
        raise ValueError("T48 original run identity or status mismatch")
    source = root / "checkpoints" / PARENT / "structure/step-0150"
    if list((root / "configs").glob("*_D_grpo-reward-sampling-T50-fromT48-format/run.json")):
        raise FileExistsError("T50 already has a run. Inspect it before attempting recovery.")
    cfg = allocate_run(root / "configs", "D_grpo-reward-sampling", "T50", "T48", notebook_feature="format")
    rid = cfg.name
    logs = root / "logs" / rid
    logs.mkdir(parents=True)
    cps = root / "checkpoints" / rid
    state = dict(run_id=rid, task="T50", from_task="T48", owner="H.W.", gpu=torch.cuda.get_device_name(),
                 source_run=PARENT, source_checkpoint="structure/step-0150", source_hashes=adapter_hashes(source),
                 seed=SEED, settings=asdict(SETTINGS), base_revision=BASE_REVISION, holdout_candidates={},
                 prompt=prompt_for("{expression}", SETTINGS.prompt)[0]["content"], metrics={})
    def status(stage, **updates):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **updates)
        write_json(cfg / "run.json", state)
        print(rid, stage, updates, flush=True)

    def evaluate(split, step):
        label = f"step-{step:04d}"
        path = root / "evaluations" / split / rid / label / "predictions.csv"
        status("evaluating " + split, evaluating_step=step)
        predict(SimpleNamespace(dtype="auto", kit=kit, adapter=cps / label, split=split,
                                prompt=SETTINGS.prompt, output=path, max_new_tokens=128))
        gc.collect()
        torch.cuda.empty_cache()
        result = audit_predictions(kit, split, path)
        write_json(path.with_name("metrics.json"), result)
        return result

    try:
        status("checking training inputs")
        baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                                           allow_patterns=["*.safetensors", "*.json", "merges.txt"])
        all_rows = read_rows(kit / "train.csv")
        ids = training_pool(all_rows, SETTINGS.prompt)
        eligible = set(ids)
        rows = [r for r in all_rows if r["id"] in eligible]
        if len(rows) != 1500 or sum(template_of(r["expression"]) == TEMPLATES[-1] for r in rows) != 250:
            raise ValueError("Unexpected eligible training population")
        schedule = make_schedule(rows)
        write_json(cfg / "training_ids.json", ids)
        write_json(cfg / "schedule.json", schedule)
        set_seed(SEED)
        base, tokenizer = load_model()
        model, count = build_adapter(base, SETTINGS, source)
        model.config.use_cache = False
        class History(TrainerCallback):
            def on_log(self, args, trainer_state, control, logs=None, **kwargs):
                with (cfg.parent.parent / "logs" / rid / "history.jsonl").open("a") as stream:
                    stream.write(json.dumps({"step": trainer_state.global_step, **(logs or {})}) + "\n")

            def on_step_end(self, args, trainer_state, control, **kwargs):
                step = trainer_state.global_step
                if step in STEPS:
                    save_adapter(model, tokenizer, cps / f"step-{step:04d}")
                if step % 25 == 0:
                    status("training GRPO", update=step)

        # Transformers passes its state positionally to both callbacks.
        common = dict(common_args(), output_dir="/content/t50-trainer")
        trainer, tracker = grpo_trainer(model, tokenizer, rows, SETTINGS, common, [History()],
                                        step_arm="text-format", schedule=schedule, order_seed=SEED)
        status("training GRPO", update=0, trainable_parameters=count)
        trainer.train()
        if trainer.state.global_step != SETTINGS.steps:
            raise RuntimeError("Optimizer stopped before the registered endpoint")
        actual = [entry["train_id"] for entry in tracker.records]
        if actual != [key for group in schedule for key in group]:
            raise RuntimeError("Observed rollout IDs differ from the training schedule")
        write_json(logs / "groups.json", tracker.records)
        del trainer, tracker, model, base
        gc.collect()
        torch.cuda.empty_cache()
        for step in STEPS:
            state["holdout_candidates"][str(step)] = evaluate("holdout", step)
        selected = select_step(state["holdout_candidates"])
        state["selected_step"] = selected
        state["metrics"]["holdout"] = state["holdout_candidates"][str(selected)]
        state["metrics"]["validation"] = evaluate("validation", selected)
        status("complete")
    except Exception as exc:
        status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("kit", type=Path)
    run(parser.parse_args().kit)
