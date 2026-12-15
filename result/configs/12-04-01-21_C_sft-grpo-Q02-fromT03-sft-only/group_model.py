"""GPU worker for one training stage or one greedy prediction pass."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import mkdtemp
import time

from baseline import CAP, load_base
from group_recipes import TrainingGroups, prompt_for, recipe
from group_workflow import drive_results, read_rows, write_json
from reward import parse_answer


def build_adapter(base, settings, warm_adapter):
    from peft import LoraConfig, PeftModel, get_peft_model

    if warm_adapter is None:
        model = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM", r=settings.rank, lora_alpha=settings.alpha,
            target_modules=list(settings.targets), lora_dropout=0.0, bias="none",
        ))
    else:
        model = PeftModel.from_pretrained(base, str(warm_adapter), is_trainable=True)
    count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            if ".lora_A." not in name and ".lora_B." not in name:
                raise ValueError(f"Unexpected trainable parameter {name}")
            param.data = param.data.float()
            count += param.numel()
    if count != settings.trainable_count or not 0 < count <= CAP:
        raise ValueError(f"Unexpected LoRA parameter count {count}")
    print(f"Trainable LoRA parameters: {count:,}", flush=True)
    return model, count


def sft_example(tokenizer, row):
    prefix = tokenizer.apply_chat_template(prompt_for(row["expression"], "starter"),
                                           tokenize=True, add_generation_prompt=True)
    answer = tokenizer.encode(f"FINAL: {int(row['answer'])}", add_special_tokens=False)
    target = answer + [tokenizer.eos_token_id]
    return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}


def sft_batch(examples, pad_id):
    import torch

    width = max(len(x["input_ids"]) for x in examples)
    ids, masks, labels = [], [], []
    for item in examples:
        n = len(item["input_ids"])
        ids.append(item["input_ids"] + [pad_id] * (width - n))
        masks.append([1] * n + [0] * (width - n))
        labels.append(item["labels"] + [-100] * (width - n))
    return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks),
            "labels": torch.tensor(labels)}


def training_rows(rows, settings):
    return [{"prompt": prompt_for(r["expression"], settings.prompt), "answer": int(r["answer"]),
             "train_id": r["id"], "difficulty": r["difficulty"]} for r in rows]


def grpo_trainer(model, tokenizer, rows, settings, common, callbacks):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    items = training_rows(rows, settings)
    tracker = TrainingGroups(items, settings, common["seed"])
    config = GRPOConfig(
        **common, max_steps=settings.steps, learning_rate=settings.lr,
        gradient_accumulation_steps=settings.accumulation, lr_scheduler_type=settings.scheduler,
        optim=settings.optimizer, num_generations=settings.group_size, max_prompt_length=128,
        max_completion_length=settings.training_tokens, temperature=settings.temperature,
        top_p=1.0, top_k=None, beta=settings.beta, loss_type="grpo", num_iterations=1,
        use_vllm=False, remove_unused_columns=False,
    )
    if config.world_size != 1:
        raise ValueError("These recipes use one GPU per run")

    class ScheduledGRPOTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            # Select at rollout time, after the previous rewards, independent of DataLoader prefetch.
            chosen = tracker.next_inputs(self.state.global_step)
            if len(chosen) != len(inputs):
                raise ValueError("Scheduled and TRL generation batch sizes differ")
            return super()._generate_and_score_completions(chosen)

    trainer_type = GRPOTrainer if settings.sampling == "shuffled" else ScheduledGRPOTrainer
    trainer = trainer_type(model=model, args=config, processing_class=tokenizer,
                           reward_funcs=tracker.score, train_dataset=Dataset.from_list(items),
                           callbacks=callbacks)
    return trainer, tracker


def save_adapter(model, tokenizer, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    pending = Path(mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    model.save_pretrained(pending, safe_serialization=True)
    tokenizer.save_pretrained(pending)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if (pending / name).stat().st_size == 0:
            raise ValueError(f"Empty adapter file {name}")
    pending.rename(target)


def train(args):
    from functools import partial
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    settings = recipe(args.task, getattr(args, "parameters", None))
    set_seed(args.seed)
    base, tokenizer, bf16 = load_base()
    model, count = build_adapter(base, settings, args.adapter)
    rows = read_rows(args.kit / "train.csv")
    if len(rows) != 1800 or len({row["id"] for row in rows}) != 1800:
        raise ValueError("Expected the 1,800 unique course training IDs")
    args.logs.mkdir(parents=True, exist_ok=True)
    common = dict(output_dir=str(args.output.parent / f"trainer-{args.stage}"),
                  seed=args.seed, per_device_train_batch_size=2 if args.stage == "sft" else settings.microbatch,
                  fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="no",
                  logging_steps=5, report_to="none", warmup_steps=0)

    class DriveHistory(TrainerCallback):
        def on_log(self, args_, state, control, logs=None, **kwargs):
            with (args.logs / "history.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

    tracker = None
    if args.stage == "sft":
        samples = Dataset.from_list([sft_example(tokenizer, row) for row in rows])
        config = TrainingArguments(**common, num_train_epochs=settings.sft_epochs, learning_rate=5e-5,
                                   gradient_accumulation_steps=4, lr_scheduler_type="linear",
                                   optim="adamw_torch")
        trainer = Trainer(model=model, args=config, processing_class=tokenizer, train_dataset=samples,
                          data_collator=partial(sft_batch, pad_id=tokenizer.pad_token_id),
                          callbacks=[DriveHistory()])
    else:
        trainer, tracker = grpo_trainer(model, tokenizer, rows, settings, common, [DriveHistory()])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train()
    stats = {"stage": args.stage, "steps": trainer.state.global_step, "seed": args.seed,
             "trainable_parameters": count, "gpu": torch.cuda.get_device_name(),
             "seconds": time.monotonic() - start, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
    if stats["steps"] != (225 * settings.sft_epochs if args.stage == "sft" else settings.steps):
        raise RuntimeError(f"Incomplete training stage: {stats['steps']} optimizer steps")
    if tracker is not None:
        stats.update(tracker.summary())
        if stats["sampled_completions"] != settings.steps * settings.microbatch * settings.accumulation:
            raise RuntimeError("Recorded generation budget differs from the recipe")
        with (args.logs / "groups.jsonl").open("w") as stream:
            for record in tracker.records:
                stream.write(json.dumps(record) + "\n")
    write_json(args.logs / "history.json", trainer.state.log_history)
    write_json(args.logs / "stats.json", stats)
    save_adapter(model, tokenizer, args.output)
    print(json.dumps(stats, indent=2), flush=True)


def predict(args):
    import torch
    from peft import PeftModel

    model, tok, _ = load_base()
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    rows = read_rows(args.kit / f"{args.split}.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out, args.output.with_suffix(".jsonl").open("w") as traces:
        writer = csv.DictWriter(out, fieldnames=["id", "answer"])
        writer.writeheader()
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            prompts = [tok.apply_chat_template(prompt_for(r["expression"], args.prompt),
                                               tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, num_beams=1,
                                     num_return_sequences=1, pad_token_id=tok.pad_token_id,
                                     use_cache=True)
            texts = tok.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for row, completion in zip(batch, texts, strict=True):
                answer = parse_answer(completion)
                writer.writerow({"id": row["id"], "answer": answer})
                traces.write(json.dumps({"id": row["id"], "completion": completion, "prediction": answer}) + "\n")
    print(f"Saved {len(rows)} greedy predictions to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo", "predict"])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--task", default="T00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parameters", type=json.loads, help="Numerical overrides for this training variant")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--prompt", choices=["starter", "without_example", "one_intermediate"], default="starter")
    args = parser.parse_args()
    root = drive_results().resolve()
    area = "evaluations" if args.stage == "predict" else "checkpoints"
    if not args.output.resolve().is_relative_to(root / area):
        parser.error(f"Output must be under the mounted Drive {area} directory")
    if args.adapter and not args.adapter.resolve().is_relative_to(root / "checkpoints"):
        parser.error("Read trained adapters from the mounted Project 2 checkpoints directory")
    if args.stage == "predict":
        predict(args)
    else:
        if not args.logs or not args.logs.resolve().is_relative_to(root / "logs"):
            parser.error("Training logs must use the mounted Drive logs directory")
        if args.stage == "sft" and (args.task != "T03" or args.adapter):
            parser.error("The supervised stage starts T03 from the frozen base")
        if args.stage == "grpo" and (args.task == "T03") != bool(args.adapter):
            parser.error("Only T03 GRPO starts from the saved supervised adapter")
        train(args)


if __name__ == "__main__":
    main()
