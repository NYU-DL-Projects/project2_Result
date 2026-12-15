"""Continue T48 with the supplied final labels and output-format rewards."""
from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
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


T50_RUN = "12-05-01-01_D_grpo-reward-sampling-T50-fromT48-format"
T50_GROUP_HASH = "dea921085a6548f14c3b31155f1288efa122a73c7889bfe12970b659717767a5"


def make_schedule(rows, mixed_ids=None):
    """Balance hard and other IDs, optionally oversampling historically mixed hard questions."""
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
    if mixed_ids is None:
        pools = [(hard_ids, 4), (other_ids, 4)]
    else:
        if not mixed_ids <= set(hard_ids):
            raise ValueError("Sampling metadata contains a question outside the eligible hard training pool")
        pools = [(mixed_ids, 3), (set(hard_ids) - mixed_ids, 1), (other_ids, 4)]
    if any(len(set(ids)) < count for ids, count in pools):
        raise ValueError("A sampling pool has too few distinct training questions")
    groups = [(cycle(ids), count) for ids, count in pools]
    schedule = []
    for _ in range(SETTINGS.steps):
        current = []
        for source, count in groups:
            selected = []
            while len(selected) < count:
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


def run(kit, task="T50"):
    import baseline
    import torch
    from huggingface_hub import snapshot_download
    from transformers import TrainerCallback, set_seed
    from group_model import build_adapter, grpo_trainer, load_model, predict, save_adapter

    settings = recipe(task)
    feature = {"T50": "format", "T51": "mixed", "T52": "expanded", "T53": "branches"}[task]
    group = "B_lora-allocation" if task == "T52" else "D_grpo-reward-sampling"
    if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name():
        raise RuntimeError(f"{task} requires one NVIDIA L4")
    root = drive_results()
    origin = json.loads((root / "configs" / PARENT / "run.json").read_bytes())
    if origin["run_id"] != PARENT or origin["stage"] != "completed both arms":
        raise ValueError("T48 original run identity or status mismatch")
    source = root / "checkpoints" / PARENT / "structure/step-0150"
    existing = list((root / "configs").glob(f"*_{group}-{task}-fromT48-{feature}/run.json"))
    if existing:
        previous = json.loads(existing[0].read_bytes())
        # The T52 launch guard stopped before trainer construction. Retry only that exact incident.
        retry_id = "12-05-02-13_B_lora-allocation-T52-fromT48-expanded"
        can_retry = (len(existing) == 1 and task == "T52" and previous.get("run_id") == retry_id
                     and previous.get("stage") == "failed" and previous.get("task") == task
                     and previous.get("error") == "ValueError('Rank expansion changed the initial adapter contribution at base_model.model.model.layers.0.self_attn.q_proj')"
                     and "update" not in previous and not (root / "checkpoints" / retry_id).exists()
                     and not (root / "logs" / retry_id / "history.jsonl").exists())
        if not can_retry:
            raise FileExistsError(f"{task} already has a run. Inspect it before attempting recovery.")
        cfg = existing[0].parent
        backup = cfg / "initialization_failure.json"
        if not backup.exists():
            write_json(backup, previous)
    else:
        cfg = allocate_run(root / "configs", group, task, "T48", notebook_feature=feature)
    rid = cfg.name
    logs = root / "logs" / rid
    logs.mkdir(parents=True, exist_ok=True)
    cps = root / "checkpoints" / rid
    state = dict(run_id=rid, task=task, from_task="T48", owner="H.W.", gpu=torch.cuda.get_device_name(),
                 source_run=PARENT, source_checkpoint="structure/step-0150", source_hashes=adapter_hashes(source),
                 seed=SEED, settings=asdict(settings), base_revision=BASE_REVISION, holdout_candidates={},
                 prompt=prompt_for("{expression}", settings.prompt)[0]["content"], metrics={})
    def status(stage, **updates):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **updates)
        write_json(cfg / "run.json", state)
        print(rid, stage, updates, flush=True)

    def evaluate(split, step):
        label = f"step-{step:04d}"
        path = root / "evaluations" / split / rid / label / "predictions.csv"
        status("evaluating " + split, evaluating_step=step)
        predict(SimpleNamespace(dtype="auto", kit=kit, adapter=cps / label, split=split,
                                prompt=settings.prompt, output=path, max_new_tokens=128))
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
        ids = training_pool(all_rows, settings.prompt)
        eligible = set(ids)
        rows = [r for r in all_rows if r["id"] in eligible]
        if len(rows) != 1500 or sum(template_of(r["expression"]) == TEMPLATES[-1] for r in rows) != 250:
            raise ValueError("Unexpected eligible training population")
        mixed_ids = None
        if task == "T51":
            group_path = root / "logs" / T50_RUN / "groups.json"
            payload = group_path.read_bytes()
            if sha256(payload).hexdigest() != T50_GROUP_HASH:
                raise ValueError("T50 training-group checksum differs from the audited source")
            hard_ids = {r["id"] for r in rows if template_of(r["expression"]) == TEMPLATES[-1]}
            mixed_ids = {g["train_id"] for g in json.loads(payload)
                         if g["train_id"] in hard_ids and 0 < g["correct"] < settings.group_size}
            if len(mixed_ids) != 117:
                raise ValueError("Expected 117 distinct training questions with mixed final correctness")
            state.update(sampling_source=T50_RUN, sampling_sha256=T50_GROUP_HASH,
                         mixed_training_ids=sorted(mixed_ids))
        if task == "T53":
            state["branch_loss_coefficient"] = 0.5
            state["holdout_gate"] = {"overall": 281, "multiply_subtract": 32}
            if state["source_hashes"]["adapter_model.safetensors"] != "78db1fc5b09926734375dcf9d23244ee92209da14414620843360730fede8723":
                raise ValueError("Unexpected T48 adapter weights")
        schedule = make_schedule(rows, mixed_ids)
        write_json(cfg / "training_ids.json", ids)
        write_json(cfg / "schedule.json", schedule)
        set_seed(SEED)
        base, tokenizer = load_model()
        if task == "T52":
            from expanded_adapter import expand_adapter
            if state["source_hashes"]["adapter_model.safetensors"] != "78db1fc5b09926734375dcf9d23244ee92209da14414620843360730fede8723":
                raise ValueError("Unexpected T48 adapter weights")
            if state["source_hashes"]["adapter_config.json"] != "52fcb6f0ebee4e3074d6c47375eec540d4e3342391bf5be6136c3222a8020f93":
                raise ValueError("Unexpected T48 adapter configuration")
            probes = [next(r for r in rows if template_of(r["expression"]) == t) for t in TEMPLATES]
            model, count, state["initialization"] = expand_adapter(base, tokenizer, settings, source, probes)
            state["holdout_gate"] = {"overall": 281, "multiply_subtract": 32}
        else:
            model, count = build_adapter(base, settings, source)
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
        common = dict(common_args(), output_dir=f"/content/{task.lower()}-trainer")
        trainer, tracker = grpo_trainer(model, tokenizer, rows, settings, common, [History()],
                                        step_arm="text-format", schedule=schedule, order_seed=SEED,
                                        use_branch_credit=task == "T53")
        status("training GRPO", update=0, trainable_parameters=count)
        trainer.train()
        if trainer.state.global_step != settings.steps:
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
        holdout = state["metrics"]["holdout"]
        if task not in ("T52", "T53") or (holdout["all"]["correct"] >= 281 and holdout["templates"][TEMPLATES[-1]]["correct"] >= 32):
            state["metrics"]["validation"] = evaluate("validation", selected)
        status("complete")
    except Exception as exc:
        status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("kit", type=Path)
    parser.add_argument("--task", choices=("T50", "T51", "T52", "T53"), default="T50")
    args = parser.parse_args()
    run(args.kit,args.task)
