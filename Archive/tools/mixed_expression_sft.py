"""T59: a matched SFT comparison on frozen T56's mixed and uniform training expressions."""
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import gc
import json
from pathlib import Path
from random import Random
from time import monotonic
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from group_recipes import allocate_run, recipe, template_of
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import parse_answer
from standard_trace import PROMPT, masked_example, messages, strict_trace

PARENT = "12-05-17-30_C_sft-grpo-T56-fromT48-equations"
STEP = "step-0100"
Q19 = "12-05-18-53_F_prompt-generation-Q19-fromT56-products-g32-hot"
HARD = "DD * DD - DD"
INIT = {"adapter_config.json": "0da756273f6767829fd3b776a8071722eb6e0c11c758862269539c8e65bf0b25",
        "adapter_model.safetensors": "7bed763c9bb06d2cdbbf7daa5986933be02c5c331636ab20e2757980fcbe227f"}


def verified_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected source checksum for {path.name}")
    return data


def select_examples(root, kit):
    config = root / "configs" / PARENT
    ids = set(json.loads(verified_bytes(config / "training_ids.json",
        "92bbf4ee9c7d9d25244faaa66736b13ef5ae4ca75ed1d79d22101e744e4ad791")))
    rows = {r["id"]: r for r in read_rows(kit / "train.csv") if r["id"] in ids}
    holdout = split_rows(kit, "holdout")
    if len(rows) != 1500 or ids.intersection(r["id"] for r in holdout):
        raise ValueError("Unexpected training split")
    held_expressions = {r["expression"] for r in holdout}
    hard_gold = {r["expression"]: int(r["answer"]) for r in rows.values() if template_of(r["expression"]) == HARD}
    data = verified_bytes(root / "evaluations/train" / Q19 / "temp1.jsonl",
                          "a58d1079960d68dfcd19d351aa219ad29f4dd365621edbacd1e5d91bd1ea2380")
    seen, correct, candidates = defaultdict(set), defaultdict(int), {}
    for line in data.splitlines():
        row = json.loads(line)
        expr, draw, text = row["expression"], row["draw"], row["completion"]
        if expr not in hard_gold or draw in seen[expr]:
            raise ValueError("Unexpected expression or duplicate draw")
        seen[expr].add(draw)
        if row["finished"] and parse_answer(text) == hard_gold[expr]:
            correct[expr] += 1
            if strict_trace(text):
                candidates.setdefault(expr, text)
    if len(seen) != 250 or any(s != set(range(32)) for s in seen.values()):
        raise ValueError("Expected 32 draws for each of 250 training expressions")
    mixed = sorted(expr for expr in correct if correct[expr] < 32)
    pool = sorted(correct)
    if len(mixed) != 97 or len(pool) != 205 or set(pool) != set(candidates) or set(pool) & held_expressions:
        raise ValueError("Archived coverage or split differs from the registered comparison")
    control = sorted(Random(SEED).sample(pool, len(mixed)))

    demos = json.loads(verified_bytes(config / "demonstrations.json",
                       "517659d0f42fecaa24faf720af1479167d184762307209c4fde119ec495ab851"))
    by_type = defaultdict(dict)
    for demo in demos:
        row = rows[demo["id"]]
        expr, text = row["expression"], demo["text"]
        kind = template_of(expr)
        if kind != HARD and expr not in held_expressions:
            if not strict_trace(text) or parse_answer(text) != int(row["answer"]):
                raise ValueError("Invalid archived rehearsal example")
            by_type[kind].setdefault(expr, text)
    rng = Random(SEED)
    common = []
    for kind, eligible in sorted(by_type.items()):
        count = 1 if kind == "DD + D * D" else 24
        common.extend({"expression": expr, "text": eligible[expr]} for expr in rng.sample(sorted(eligible), count))
    if len(common) != 97:
        raise ValueError("Expected 97 shared rehearsal examples")
    return {"shared": common, **{arm: [{"expression": e, "text": candidates[e]} for e in expressions]
                                for arm, expressions in (("targeted", mixed), ("uniform", control))}}


def run(kit):
    import baseline
    import torch
    from group_model import build_adapter, load_model, predict, save_adapter, sft_batch
    from huggingface_hub import snapshot_download
    from transformers import Trainer, TrainingArguments, set_seed

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("T59 requires one NVIDIA L4")
    root = drive_results()
    parent = root / "checkpoints" / PARENT / STEP
    examples = select_examples(root, kit)
    parent_config = json.loads((root / "configs" / PARENT / "run.json").read_bytes())
    if parent_config["selected"] != STEP or parent_config["prompt"] != PROMPT or adapter_hashes(parent) != INIT:
        raise ValueError("Wrong T56 source adapter or prompt")
    baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION, local_files_only=True)
    if list((root / "configs").glob("*_C_sft-grpo-T59-fromT56-mixed/run.json")):
        raise FileExistsError("Inspect the existing T59 run before retrying")
    cfg = allocate_run(root / "configs", "C_sft-grpo", "T59", "T56", notebook_feature="mixed")
    rid = cfg.name
    Path("/content/t59-run-id.txt").write_text(rid)
    write_json(cfg / "examples.json", examples)
    state = dict(run_id=rid, parent=PARENT, checkpoint=STEP, source_hashes=INIT, source_draws=Q19,
                 gpu=torch.cuda.get_device_name(), base_revision=BASE_REVISION, seed=SEED, prompt=PROMPT,
                 settings=dict(epochs=1, lr=1.5e-5, batch=8, max_new_tokens=128, grpo_steps=0),
                 fit={}, metrics={}, stage="ready")
    def status(stage):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(cfg / "run.json", state)
        print(rid, stage, flush=True)

    try:
        for arm in ("targeted", "uniform"):
            if adapter_hashes(parent) != INIT:
                raise ValueError("Source adapter changed")
            status("training " + arm)
            set_seed(SEED)
            base, tok = load_model()
            model, count = build_adapter(base, recipe("T48"), parent)
            model.config.use_cache = False
            rows = examples[arm] + examples["shared"]
            data = [masked_example(tok, r["expression"], r["text"]) for r in rows]
            args = TrainingArguments(**dict(common_args(), output_dir="/content/t59-" + arm), num_train_epochs=1,
                                     per_device_train_batch_size=8, learning_rate=1.5e-5, optim="adamw_torch",
                                     remove_unused_columns=False)
            trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=partial(sft_batch, pad_id=tok.pad_token_id))
            start = monotonic()
            trainer.train()
            seconds = monotonic() - start
            if trainer.state.global_step != 25:
                raise ValueError("Expected 25 optimizer updates")
            endpoint = root / "checkpoints" / rid / arm
            save_adapter(model, tok, endpoint)
            write_json(root / "logs" / rid / (arm + ".json"), trainer.state.log_history)
            state["fit"][arm] = dict(steps=25, seconds=seconds, parameters=count, examples=len(data), hashes=adapter_hashes(endpoint))
            del trainer, model, base, tok
            gc.collect()
            torch.cuda.empty_cache()
            status("evaluating " + arm)
            dest = root / "evaluations/holdout" / rid / arm / "predictions.csv"
            predict(SimpleNamespace(dtype="auto", adapter=endpoint, kit=kit, split="holdout", prompt="standard",
                                    output=dest, max_new_tokens=128), render_prompt=messages)
            scores = audit_predictions(kit, "holdout", dest)
            state["metrics"][arm] = scores
            write_json(dest.with_name("metrics.json"), scores)
            status(f"scored {arm} {scores['all']['correct']}/300 and {scores['templates'][HARD]['correct']}/50")
            gc.collect()
            torch.cuda.empty_cache()
        if adapter_hashes(parent) != INIT:
            raise ValueError("Parent adapter changed after training")
        status("complete")
    except Exception as exc:
        state["error"] = repr(exc)
        status("failed")
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
