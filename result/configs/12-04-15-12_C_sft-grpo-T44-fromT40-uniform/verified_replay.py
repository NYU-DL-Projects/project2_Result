"""Construct the two matched T44 corpora from model-generated training responses only."""

import hashlib
import json
from functools import partial

from partial_product_traces import HARD, verified
from group_recipes import TEMPLATES, template_of
from prompt_holdout import SOURCE


def replay_data(rows, groups, focus_ids, source_config, arm):
    if arm not in ("focused", "uniform"):
        raise ValueError("Choose focused or uniform replay")
    training = {row["id"]: row for row in rows}
    original = [json.loads(line) for line in (source_config / "sft-examples.jsonl").read_text().splitlines()]
    old_ids = {example["id"] for example in original}
    if len(original) != len(old_ids) or len(old_ids) != 480 or not old_ids <= training.keys():
        raise ValueError("Expected all 480 original eligible T40 supervised questions")

    def rank(key, label):
        return hashlib.sha256(f"42|{label}|{key}".encode()).digest()

    gold = {}
    for group in groups:
        key = group["train_id"]
        row = training[key]
        if key in old_ids or not HARD.fullmatch(row["expression"]):
            continue
        for draw in group["draws"]:
            text = draw["completion"]
            if draw["base"] != 1 or not verified(row, text):
                continue
            if key not in gold or rank(text, "trace") < rank(gold[key], "trace"):
                gold[key] = text
    focus = set(focus_ids)
    focused = sorted(gold.keys() & focus, key=lambda key: rank(key, "slot"))
    uniform_pool = sorted(gold.keys() - focus, key=lambda key: rank(key, "uniform"))
    if (len(focused), len(uniform_pool)) != (50, 107):
        raise ValueError("T40 provenance or verified candidate coverage changed")
    hard_ids = focused if arm == "focused" else uniform_pool[:50]
    hard_ids = sorted(hard_ids, key=lambda key: rank(key, "slot"))
    hard = [
        {"id": key, "expression": training[key]["expression"], "completion": gold[key]} for key in hard_ids
    ]
    broad = []
    for template in TEMPLATES[:-1]:
        subset = sorted(
            (e for e in original if template_of(e["expression"]) == template),
            key=lambda e: rank(e["id"], "broad"),
        )
        if len(subset) < 30:
            raise ValueError("Insufficient matched broad replay")
        broad.extend({k: e[k] for k in ("id", "expression", "completion")} for e in subset[:30])
    broad.sort(key=lambda e: rank(e["id"], "order"))
    examples = []
    for pos, item in enumerate(hard):
        examples.extend(broad[3 * pos : 3 * pos + 3])
        examples.append(item)
    assert len({e["id"] for e in examples}) == 200
    return examples


def supervised_warm_start(model, tokenizer, examples, settings, device, output, logs):
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments
    from group_model import sft_example, sft_batch, save_adapter
    from group_recipes import prompt_for
    from prompt_holdout import save
    import time

    samples = [
        sft_example(tokenizer, prompt_for(e["expression"], settings.prompt), e["completion"])
        for e in examples
    ]
    if any(len(s["input_ids"]) > 256 for s in samples):
        raise ValueError("Unexpected truncation of replay target")
    args = TrainingArguments(
        output_dir=str(output / "trainer-sft"),
        seed=42,
        data_seed=42,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-6,
        lr_scheduler_type="linear",
        warmup_steps=0,
        optim="adamw_torch",
        save_strategy="no",
        logging_steps=1,
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_pin_memory=device == "cuda",
        bf16=device == "cuda",
        fp16=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(samples),
        data_collator=partial(sft_batch, pad_id=tokenizer.pad_token_id),
    )
    start = time.monotonic()
    trainer.train()
    elapsed = time.monotonic() - start
    assert trainer.state.global_step == 25
    save_adapter(model, tokenizer, output / "sft")
    save(logs / "sft-history.json", trainer.state.log_history)
    return {
        "steps": 25,
        "seconds": elapsed,
        "examples": 200,
        "hard": 50,
        "broad": 150,
        "lr": 5e-6,
        "source_teacher": SOURCE,
    }
