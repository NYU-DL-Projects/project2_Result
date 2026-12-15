"""T48. Run both reward arms on a single L4 after one final-answer-only SFT."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import gc
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from types import SimpleNamespace

from chain_reward import trace_level
from group_recipes import GROUP_NAMES, TEMPLATES, allocate_run, prompt_for, recipe, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json

PARENT = "12-04-04-16_D_grpo-reward-sampling-T35-fromT21-reference"
BASE_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SEED = 42
SETTINGS = recipe("T48")


def adapter_hashes(folder):
    return {name: sha256((folder / name).read_bytes()).hexdigest()
            for name in ("adapter_config.json", "adapter_model.safetensors")}


def balanced_examples(rows, samples):
    from reward import parse_answer
    by_id = {r["id"]: r for r in rows}
    by_template = defaultdict(dict)
    for item in samples:
        row = by_id[item["id"]]
        lines = item["completion"].strip().splitlines()
        if len(lines) < 2 or not item["finished"] or parse_answer(item["completion"]) != int(row["answer"]):
            continue
        if not re.fullmatch(r"FINAL:\s*[+-]?\d+", lines[-1]) or not any("=" in x for x in lines[:-1]):
            continue
        by_template[template_of(row["expression"])].setdefault(row["id"], dict(
            id=row["id"], expression=row["expression"], working="\n".join(lines[:-1]),
            answer=row["answer"], sample=item["sample"]))
    n = min(80, *(len(by_template[t]) for t in TEMPLATES))
    if not n:
        raise ValueError("Missing eligible final-answer-correct examples for at least one template")
    rng = random.Random(SEED)
    examples = [item for t in TEMPLATES for item in rng.sample(list(by_template[t].values()), n)]
    rng.shuffle(examples)
    return examples, {t: len(by_template[t]) for t in TEMPLATES}


def masked_example(tok, row):
    prompt = tok.apply_chat_template(prompt_for(row["expression"], SETTINGS.prompt),
                                     tokenize=True, add_generation_prompt=True)
    prefix = prompt + tok.encode(row["working"] + "\nFINAL: ", add_special_tokens=False)
    target = tok.encode(str(row["answer"]), add_special_tokens=False) + [tok.eos_token_id]
    return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}


def common_args():
    return dict(seed=SEED, data_seed=SEED, bf16=True, fp16=False, gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="no",
                report_to="none", logging_steps=5, warmup_steps=0, output_dir="/content/t48-trainer")


def fit(source, out, logs, rows, arm, examples=None, expected_initial=None):
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from group_model import build_adapter, grpo_trainer, load_model, save_adapter, sft_batch
    set_seed(SEED)
    base, tok = load_model()
    model, count = build_adapter(base, SETTINGS, source)
    model.config.use_cache = False
    initial = sha256()
    for name, param in sorted(model.named_parameters()):
        if param.requires_grad:
            initial.update(name.encode())
            initial.update(param.detach().cpu().numpy().tobytes())
    logs.mkdir(parents=True, exist_ok=True)
    init = {"source": str(source), "source_hashes": adapter_hashes(source),
            "trainable_sha256": initial.hexdigest(), "trainable_parameters": count}
    write_json(logs / "initialization.json", init)
    if expected_initial and expected_initial != init["trainable_sha256"]:
        raise ValueError("Different initial trainable weights before GRPO")

    class History(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            with (log_dir / "history.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

        def on_step_end(self, args, state, control, **kwargs):
            if arm != "shared" and state.global_step % SETTINGS.save_every == 0:
                save_adapter(model, tok, out / f"step-{state.global_step:04d}")

    log_dir = logs
    tracker = None
    if arm == "shared":
        trainer = Trainer(model=model, args=TrainingArguments(**common_args(), num_train_epochs=1,
                          per_device_train_batch_size=8, learning_rate=2.5e-5, optim="adamw_torch",
                          remove_unused_columns=False), train_dataset=[masked_example(tok, e) for e in examples],
                          data_collator=partial(sft_batch, pad_id=tok.pad_token_id), callbacks=[History()])
    else:
        trainer, tracker = grpo_trainer(model, tok, rows, SETTINGS, common_args(), [History()],
                                        step_arm="chain-" + arm, order_seed=SEED)
    trainer.train()
    if arm == "shared":
        save_adapter(model, tok, out)
    else:
        if trainer.state.global_step != SETTINGS.steps or len(tracker.records) != SETTINGS.steps * SETTINGS.prompts_per_step:
            raise RuntimeError("GRPO update or prompt count mismatch")
        write_json(logs / "groups.json", tracker.records)
        print(tracker.summary(), flush=True)
    return init


def run(kit):
    import torch
    import baseline
    from huggingface_hub import snapshot_download
    from group_model import predict, sample
    if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("T48 requires a single NVIDIA L4")
    root = drive_results()
    baseline.MODEL = snapshot_download(baseline.MODEL, revision=BASE_REVISION,
                                      allow_patterns=["*.safetensors", "*.json", "merges.txt"])
    parent = root / "checkpoints" / PARENT / "grpo/step-0225"
    source = json.loads((root / "configs" / PARENT / "run.json").read_text())
    if source["run_id"] != PARENT or source["task"] != "T35" or source["change"] != "reference":
        raise ValueError("Parent identity mismatch")
    hashes = adapter_hashes(parent)
    if any(f.is_file() for f in (root / "configs").glob("*_C_sft-grpo-T48-fromT35-chain/run.json")):
        raise FileExistsError("Existing T48 pair found. Inspect its status before any recovery.")
    cfg = allocate_run(root / "configs", GROUP_NAMES["C"], "T48", "T35", notebook_feature="chain")
    run_id = cfg.name
    state = dict(run_id=run_id, task="T48", owner="H.W.", from_task="T35", source_run=PARENT,
                 parent_step=225, parent_hashes=hashes, seed=SEED, base_revision=BASE_REVISION,
                 settings=asdict(SETTINGS), gpu=torch.cuda.get_device_name(), metrics={})
    def status(stage):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(cfg / "run.json", state)
        print(run_id, stage, flush=True)

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    def evaluate(arm, adapter):
        status("evaluating " + arm)
        metrics = {}
        for split in ("holdout", "validation"):
            dst = root / "evaluations" / split / run_id / arm / "predictions.csv"
            predict(SimpleNamespace(dtype="auto", kit=kit, adapter=adapter, split=split,
                                    prompt=SETTINGS.prompt, output=dst, max_new_tokens=128))
            release()
            m = audit_predictions(kit, split, dst)
            traces = [json.loads(s) for s in dst.with_suffix(".jsonl").read_text().splitlines()]
            levels = Counter(trace_level(r["expression"], t["completion"])
                             for r, t in zip(split_rows(kit, split), traces, strict=True)
                             if template_of(r["expression"]) in TEMPLATES[3:])
            m["two_operation_structure_counts"] = dict(levels)
            write_json(dst.with_name("metrics.json"), m)
            metrics[split] = m
        state["metrics"][arm] = metrics
        # Existing distinct T45 L4 evaluation is 298/300. A second >=297 triggers H.W.'s stop.
        score = metrics["validation"]["all"]["correct"]
        print(arm, score, "/300", flush=True)
        if score >= 297:
            status("paused at validation reporting trigger")
            return True
        return False

    try:
        rows = read_rows(kit / "train.csv")
        ids = training_pool(rows, SETTINGS.prompt)
        if len(ids) != 1500:
            raise ValueError("Expected 1500 training IDs outside the holdout")
        keep = set(ids)
        rows = [r for r in rows if r["id"] in keep]
        write_json(cfg / "training_ids.json", ids)
        data = root / "evaluations/train" / run_id
        status("sampling train-only working with frozen T35 step 225")
        sample(SimpleNamespace(seed=SEED, kit=kit, pool=cfg / "training_ids.json", adapter=parent,
                               max_new_tokens=128, temperature=1.0, prompt=SETTINGS.prompt,
                               samples=4, output=data))
        release()
        with (data / "completions.jsonl").open() as stream:
            examples, eligible = balanced_examples(rows, (json.loads(s) for s in stream))
        state.update(eligible_per_template=eligible, supervised_examples=len(examples))
        write_json(data / "sft_examples.json", examples)
        shared = root / "checkpoints" / run_id / "shared-sft"
        logs = root / "logs" / run_id
        status("training shared final-answer-only SFT")
        fit(parent, shared, logs / "shared", rows, "shared", examples)
        release()
        shared_hash = adapter_hashes(shared)
        state["shared_hashes"] = shared_hash
        if evaluate("shared", shared):
            return
        reference = None
        for arm in ("reference", "structure"):
            if adapter_hashes(shared) != shared_hash:
                raise ValueError("Shared SFT adapter changed")
            status("training GRPO " + arm)
            out = shared.parent / arm
            init = fit(shared, out, logs / arm, rows, arm, expected_initial=reference[0] if reference else None)
            release()
            ids_now = [r["train_id"] for r in json.loads((logs / arm / "groups.json").read_text())]
            matched = (init["trainable_sha256"], ids_now)
            if arm == "reference":
                reference = matched
            elif matched != reference:
                raise ValueError("Arms differed in initial weights or prompt schedule")
            if evaluate(arm, out / f"step-{SETTINGS.steps:04d}"):
                return
        status("completed both arms")
    except Exception as exc:
        state["error"] = repr(exc)
        status("failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kit", type=Path)
    run(parser.parse_args().kit)
