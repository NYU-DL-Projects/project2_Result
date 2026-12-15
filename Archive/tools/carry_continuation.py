"""Compare GRPO alone (T43) with matched verified SFT replay followed by the same GRPO (T44)."""

import argparse
from dataclasses import replace
import json
import random
import sys
import time
from pathlib import Path

from group_recipes import holdout_ids, recipe
from group_workflow import read_rows
from partial_product_traces import EQUATION, HARD
from prompt_holdout import BASE_WEIGHTS_SHA256, CONTROL, SOURCE, evaluate_split, fingerprint, save

STEPS = (12, 24, 36)
HARD_TEMPLATE = "DD * DD - DD"


def two_true_products(expression, completion):
    match = HARD.fullmatch(expression)
    if not match:
        return False
    a, b, _ = map(int, match.groups())
    lines = [line.strip() for line in completion.replace("×", "*").splitlines() if line.strip()]
    equations = [EQUATION.fullmatch(line) for line in lines[:2]]
    if len(equations) != 2 or not all(equations):
        return False
    terms = []
    for equation in equations:
        left, op, right, product = equation.groups()
        x, y = int(left), int(right)
        if op != "*" or x * y != int(product):
            return False
        terms.append(sorted((x, y)))
    return any(
        sorted(terms) == sorted((sorted((x, 10 * (y // 10))), sorted((x, y % 10))))
        for x, y in ((a, b), (b, a))
    )


def schedule_for(rows, groups):
    train = {r["id"]: r for r in rows}
    focus = set()
    for group in groups:
        key = group["train_id"]
        row = train[key]
        if 0 < group["correct"] < 8 and any(
            draw["prediction"] != int(row["answer"])
            and two_true_products(row["expression"], draw["completion"])
            for draw in group["draws"]
        ):
            focus.add(key)
    if len(focus) != 72:
        raise ValueError("Expected the 72 unique T40 mixed-success training IDs with this error")
    order = sorted(focus)
    random.Random(42).shuffle(order)
    broad = iter(g["train_id"] for g in groups if g["train_id"] not in focus)
    schedule = []
    for i in range(36):
        batch = order[2 * i : 2 * i + 2]
        while len(batch) < 8:
            key = next(broad)
            if key not in batch:
                batch.append(key)
        schedule.append(batch)
    return sorted(focus), schedule


def main(project, base_dir, drive, run_name, control_dir, device, mode, replay=None, matched_run=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from peft import PeftModel

    kit = project / "Archive/project2_starterkit"
    sys.path.insert(0, str(kit))
    from group_model import build_adapter, grpo_trainer, save_adapter
    from group_workflow import paired

    if (
        not drive.is_dir()
        or drive.name != "DL_Project2"
        or not (drive / "result/checkpoints" / SOURCE / "adapter/adapter_config.json").is_file()
    ):
        raise ValueError("Use the existing mounted DL_Project2 Drive directory")
    if device != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA L4" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("H.W. experiments require a Colab NVIDIA L4 with bf16 support")
    if fingerprint(base_dir / "model.safetensors") != BASE_WEIGHTS_SHA256:
        raise ValueError("Wrong course base")
    chosen_manifest = json.loads(
        (project / "result/manifests" / (SOURCE + "_winning-adapter.json")).read_bytes()
    )
    adapter = project / chosen_manifest["local_path"]
    if (
        fingerprint(adapter / "adapter_model.safetensors")
        != chosen_manifest["files"]["adapter_model.safetensors"]["sha256"]
    ):
        raise ValueError("T40 step 275 adapter required")
    control_protocol = json.loads((control_dir / "protocol.json").read_bytes())
    if any(
        control_protocol[key] != value
        for key, value in {
            "source": SOURCE,
            "checkpoint": "step-0275",
            "device": device,
            "adapter_sha256": chosen_manifest["files"]["adapter_model.safetensors"]["sha256"],
            "base_sha256": BASE_WEIGHTS_SHA256,
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 128,
        }.items()
    ):
        raise ValueError("Q12 control must use the same device, model, checkpoint and greedy decoder")
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token

    def frozen():
        return AutoModelForCausalLM.from_pretrained(
            base_dir, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)

    base = frozen()
    eos = base.generation_config.eos_token_id
    ends = {eos} if isinstance(eos, int) else set(eos)
    result = project / "result"
    cfg = result / "configs" / run_name
    logs = result / "logs" / run_name
    held = result / "evaluations/holdout" / run_name
    val = result / "evaluations/validation" / run_name
    ckpt = drive / "result/checkpoints" / run_name
    cfg.mkdir(exist_ok=True, parents=True)
    logs.mkdir(exist_ok=True, parents=True)
    train = read_rows(kit / "train.csv")
    holdout = set(holdout_ids(train))
    rows = [r for r in train if r["id"] not in holdout]
    groups = [
        json.loads(l) for l in (result / "logs" / SOURCE / "grpo/groups.jsonl").read_text().splitlines()
    ]
    focus, schedule = schedule_for(rows, groups)
    assert all(len(set(batch)) == 8 and not (set(batch) & holdout) for batch in schedule)
    # Keep full 64-draw GRPO groups and the T40 outcome reward. The smaller learning rate limits drift from the parent.
    if replay == "split-subtract":
        task, parent = "T46", "T44"
        if not matched_run or Path(matched_run).name != matched_run:
            raise ValueError("Provide the completed, matched T44 focused run")
        matched = json.loads((result / "configs" / matched_run / "run.json").read_bytes())
        if (
            matched["task"],
            matched["replay"],
            matched["status"],
            matched["source_run"],
            matched["device"],
        ) != ("T44", "focused", "complete", SOURCE, device):
            raise ValueError("The matched comparison must be a completed focused T44 on the same device")
    else:
        task, parent = ("T44" if replay else "T43"), "T40"
    if f"-{task}-from{parent}-" not in run_name:
        raise ValueError("Run ID must match the requested experiment")
    settings = recipe(task)
    if task == "T43":
        change = run_name.split("-T43-fromT40-")[-1]
        temperatures = {"carry-replay": 1.0, "hot": 1.2}
        if change not in temperatures:
            raise ValueError("Unknown T43 temperature variant")
        settings = replace(settings, temperature=temperatures[change])
    record = {
        "task": task,
        "replay": replay,
        "from_task": parent,
        "run_id": run_name,
        "source_run": SOURCE,
        "source_checkpoint": "step-0275",
        "device": device,
        "dtype": "bf16 frozen base, fp32 trainable LoRA",
        "seed": 42,
        "steps": 36,
        "lr": settings.lr,
        "rollout_temperature": settings.temperature,
        "group_size": 8,
        "prompt_groups_per_update": 8,
        "max_new_tokens": 128,
        "parameters": 549888,
        "source_sha256": chosen_manifest["files"]["adapter_model.safetensors"]["sha256"],
        "holdout_selection": "Include step 0. Require at least +2 correct over the same-device control, no more invalids and no loss on multiply–subtract. Among eligible steps, choose highest total with ties going to the earliest.",
    }
    if matched_run:
        record["matched_run"] = matched_run
    if mode == "train":
        if (cfg / "run.json").exists() or ckpt.exists():
            raise ValueError("The run already exists; inspect it before retrying")
        ckpt.mkdir()
        record["status"] = "running"
        save(cfg / "run.json", record)
        save(cfg / "schedule.json", {"eligible_ids": focus, "batches": schedule})
        model, count = build_adapter(base, settings, adapter)
        assert count == 549888
        if replay:
            from verified_replay import replay_data, supervised_warm_start

            if replay == "split-subtract":
                from split_subtraction import checked_examples

                examples = checked_examples(project, result / "evaluations/train" / run_name)
                matched_examples = [
                    json.loads(l)
                    for l in (result / "configs" / matched_run / "sft-examples.jsonl")
                    .read_text()
                    .splitlines()
                ]
                changed = sum(
                    x["completion"] != y["completion"]
                    for x, y in zip(examples, matched_examples, strict=True)
                )
                assert [x["id"] for x in examples] == [
                    y["id"] for y in matched_examples
                ] and 40 <= changed <= 46
                record["replaced_demonstrations"] = changed
            else:
                examples = replay_data(rows, groups, focus, result / "configs" / SOURCE, replay)
            with (cfg / "sft-examples.jsonl").open("w") as stream:
                for item in examples:
                    stream.write(json.dumps(item) + "\n")
            try:
                record["sft"] = supervised_warm_start(model, tok, examples, settings, device, ckpt, logs)
                save(cfg / "run.json", record)
            except BaseException as error:
                record.update(status="failed", error=f"SFT {type(error).__name__}: {error}")
                save(cfg / "run.json", record)
                raise
            # Give both supervised arms the same random seed for subsequent GRPO rollouts.
            model.zero_grad(set_to_none=True)
            set_seed(42)
        common = {
            "output_dir": str(ckpt / "trainer"),
            "seed": 42,
            "fp16": False,
            "bf16": device == "cuda",
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "save_strategy": "no",
            "report_to": "none",
            "logging_steps": 1,
            "warmup_steps": 0,
            "disable_tqdm": True,
            "dataloader_pin_memory": device == "cuda",
        }

        # On MPS the pinned Trainer has no bf16 AMP mode. Frozen tensors remain bf16 and adapters remain fp32.
        class Evidence(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                with (project / "result/logs" / run_name / "history.jsonl").open("a") as f:
                    f.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step in STEPS:
                    save_adapter(model, tok, ckpt / f"step-{state.global_step:04d}")

        try:
            trainer, tracker = grpo_trainer(
                model, tok, rows, settings, common, [Evidence()], "reference", {}, schedule, 42
            )
            start = time.monotonic()
            trainer.train()
            elapsed = time.monotonic() - start
            assert (
                trainer.state.global_step == 36
                and [g["train_id"] for g in tracker.records] == sum(schedule, [])
                and all(len(g["draws"]) == 8 for g in tracker.records)
            )
            assert all(d["base"] == d["reward"] for g in tracker.records for d in g["draws"])
            save(
                logs / "stats.json",
                dict(tracker.summary(), steps=36, seconds=elapsed, trainable_parameters=count),
            )
            with (logs / "groups.jsonl").open("w") as f:
                for group in tracker.records:
                    f.write(json.dumps(group) + "\n")
            record["status"] = "trained"
            save(cfg / "run.json", record)
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            save(cfg / "run.json", record)
            raise
        return
    old = json.loads((cfg / "run.json").read_bytes())
    assert (
        old["status"] in ("trained", "complete") and old["device"] == device and old.get("replay") == replay
    )

    def score(path, split, folder):
        model = PeftModel.from_pretrained(base, path).eval()
        model.requires_grad_(False)
        try:
            return evaluate_split(kit, model, tok, device, ends, split, CONTROL, folder)
        finally:
            model.unload()

    if mode in ("test", "test-trained"):
        selection = json.loads((held / "selection.json").read_bytes())
        selected = selection["selected"]
        assert old["status"] == "complete" and old["selected_step"] == selected
        if mode == "test-trained":
            # Export the best new checkpoint even when the promotion rule retained the parent.
            # This choice is frozen on labeled training holdout before opening any test predictions.
            if selected:
                raise ValueError("Use the promoted checkpoint export for this run")
            selected = selection["best_trained"]
            assert old["best_trained_step"] == selected
        if selected:
            score(ckpt / f"step-{selected:04d}", "test", project / "Archive/test_result_artifacts" / run_name)
        return

    base_metrics = json.loads((control_dir / "holdout" / CONTROL / "metrics.json").read_bytes())
    if replay:
        score(ckpt / "sft", "holdout", held / "sft")
        score(ckpt / "sft", "validation", val / "sft")
    metrics = {0: base_metrics}
    for step in STEPS:
        metrics[step] = score(ckpt / f"step-{step:04d}", "holdout", held / f"step-{step:04d}")
    eligible = [
        s
        for s in STEPS
        if metrics[s]["all"]["correct"] >= base_metrics["all"]["correct"] + 2
        and metrics[s]["all"]["invalid"] <= base_metrics["all"]["invalid"]
        and metrics[s]["templates"][HARD_TEMPLATE]["correct"]
        >= base_metrics["templates"][HARD_TEMPLATE]["correct"]
    ]
    selected = max(eligible, key=lambda step: metrics[step]["all"]["correct"]) if eligible else 0
    best_trained = max(STEPS, key=lambda step: metrics[step]["all"]["correct"])
    save(
        held / "selection.json",
        {
            "metrics": metrics,
            "selected": selected,
            "best_trained": best_trained,
            "rule": record["holdout_selection"],
        },
    )
    if selected:
        measured = score(ckpt / f"step-{selected:04d}", "validation", val)
        save(
            val / "control-comparison.json",
            paired(kit, control_dir / "validation" / CONTROL / "predictions.csv", val / "predictions.csv"),
        )
    else:
        measured = json.loads((control_dir / "validation" / CONTROL / "metrics.json").read_bytes())
    if selected == 0 or best_trained != selected:
        diagnostic = score(ckpt / f"step-{best_trained:04d}", "validation", val / "best-trained")
    else:
        diagnostic = measured
    old.update(
        status="complete",
        selected_step=selected,
        validation_correct=measured["all"]["correct"],
        best_trained_step=best_trained,
        best_trained_validation=diagnostic["all"]["correct"],
    )
    save(cfg / "run.json", old)
    print(old, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "test", "test-trained"])
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--control-dir", required=True, type=Path)
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--replay", choices=["focused", "uniform", "split-subtract"])
    parser.add_argument("--matched-run")
    a = parser.parse_args()
    main(
        a.project.resolve(),
        a.base_dir.resolve(),
        a.drive.resolve(),
        a.name,
        a.control_dir.resolve(),
        a.device,
        a.mode,
        a.replay,
        a.matched_run,
    )
