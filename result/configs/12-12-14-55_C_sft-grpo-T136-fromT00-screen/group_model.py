"""GPU worker for one training stage, one greedy prediction pass or one sampling pass."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import mkdtemp
import time

from baseline import CAP, MODEL, load_base
from dataclasses import replace

from group_recipes import (FOCUSED_REPLAY_TASKS, SCHEDULED_GRPO_TASKS, FULL_MAIN_POOLS, MAIN_REWARD_ARMS, MLP_TARGETS, PROMPT_TEMPLATES,
                           RECIPE_SFT_EPOCHS, REFERENCE_REWARD_TASKS, SFT_CONTINUATIONS, SFT_SETTINGS, TWO_STAGE_POOLS, TWO_STAGE_TASKS, WARM_STARTS,
                           TrainingGroups, STEP_ARMS, STEP_TASKS, TEMPLATES, first_operation, fit_to_pool,
                           holdout_ids, prompt_excluded_ids, prompt_for, recipe, step_pool, template_of)
from group_workflow import drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer


DTYPES = ("auto", "bf16", "fp16", "fp32")
SAMPLE_PROMPTS = 16  # Questions per sampling call; each is repeated once per requested sample.
SAMPLE_SEQUENCES = 256  # Upper bound on sequences per call, reached at 16 samples per question.
KL_CHUNK = 4  # Sequences per forward pass of the KL monitor, to keep its logits small.


def masked_kl(policy, reference, mask):
    """Mean k3 estimate of KL(policy || reference) over completion tokens only, in float32.

    Padding after EOS is dropped before exponentiating, and the log-ratio is capped so a single extreme token
    cannot overflow. Returns None when the batch has no completion tokens.
    """
    valid = mask.bool()
    if not valid.any():
        return None
    delta = (reference[valid].float() - policy[valid].float()).clamp(max=80.0)
    return (delta.exp() - delta - 1).mean().item()


def load_model(dtype="auto"):
    """`auto` is the course loader: bf16 on GPUs that support it, otherwise fp16."""
    if dtype == "auto":
        model, tok, _ = load_base()
        return model, tok
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime.")
    if dtype == "bf16" and torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("This GPU has no native bf16 support")
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch_dtype,
                                                 attn_implementation="sdpa").to("cuda")
    return model, tok


def completion_length(ids, end_ids):
    """Generated tokens up to and including the first end token, and whether generation ended by itself."""
    for index, token in enumerate(ids):
        if token in end_ids:
            return index + 1, True
    return len(ids), False


def build_adapter(base, settings, warm_adapter):
    from peft import LoraConfig, PeftModel, get_peft_model

    if warm_adapter is None:
        lora_kwargs = dict(
            task_type="CAUSAL_LM", r=settings.rank, lora_alpha=settings.alpha,
            target_modules=list(settings.targets), lora_dropout=0.0, bias="none",
        )
        if settings.mlp_rank is not None and settings.mlp_rank != settings.rank:
            mlp = [t for t in settings.targets if t in MLP_TARGETS]
            if mlp:
                lora_kwargs["rank_pattern"] = {t: settings.mlp_rank for t in mlp}
                lora_kwargs["alpha_pattern"] = {t: settings.alpha for t in mlp}
        model = get_peft_model(base, LoraConfig(**lora_kwargs))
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


def sft_example(tokenizer, prompt, target, char_weights=None):
    """Supervise only the target tokens and the closing EOS; the prompt is masked from the loss. With per-character
    weights of the target, each target token takes the largest weight of its characters (the EOS weighs 1)."""
    prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    encoded = tokenizer(target, add_special_tokens=False, return_offsets_mapping=char_weights is not None)
    ids = encoded["input_ids"] + [tokenizer.eos_token_id]
    example = {"input_ids": prefix + ids, "labels": [-100] * len(prefix) + ids}
    if char_weights is not None:
        if len(char_weights) != len(target):
            raise ValueError("One weight per target character is needed")
        token_weights = [max(char_weights[a:b], default=1.0) for a, b in encoded["offset_mapping"]] + [1.0]
        example["target_weight"] = [0.0] * len(prefix) + token_weights
    return example


def sft_batch(examples, pad_id):
    import torch

    width = max(len(x["input_ids"]) for x in examples)
    ids, masks, labels = [], [], []
    for item in examples:
        n = len(item["input_ids"])
        ids.append(item["input_ids"] + [pad_id] * (width - n))
        masks.append([1] * n + [0] * (width - n))
        labels.append(item["labels"] + [-100] * (width - n))
    batch = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks),
             "labels": torch.tensor(labels)}
    if "target_weight" in examples[0]:
        if isinstance(examples[0]["target_weight"], list):  # One weight per position (T136, T137).
            batch["target_weight"] = torch.tensor([item["target_weight"] + [0.0] * (width - len(item["target_weight"]))
                                                   for item in examples])
        else:  # One weight per example.
            batch["target_weight"] = torch.tensor([item["target_weight"] for item in examples])
    return batch


def target_weights(labels, weights):
    """Weights aligned with the shifted targets: one per example broadcast, or one per position shifted like labels."""
    targets = labels[:, 1:]
    return weights[:, None].expand_as(targets) if weights.dim() == 1 else weights[:, 1:]


def weighted_target_count(batch):
    return (batch["labels"][:, 1:].ne(-100) * target_weights(batch["labels"], batch["target_weight"])).sum()


def weighted_causal_loss(logits, labels, weights, total):
    from torch.nn.functional import cross_entropy

    targets = labels[:, 1:]
    valid = targets.ne(-100)
    losses = cross_entropy(logits[:, :-1][valid].float(), targets[valid], reduction="none")
    return (losses * target_weights(labels, weights)[valid]).sum() / total


def weighted_sft_trainer(trainer_type):
    class WeightedSFTTrainer(trainer_type):
        def get_batch_samples(self, epoch_iterator, num_batches, device):
            batches, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
            total = sum(weighted_target_count(batch) for batch in batches).to(device) if batches else None
            return batches, total

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            model_inputs = {k: v for k, v in inputs.items() if k not in ("labels", "target_weight")}
            outputs = model(**model_inputs)
            total = num_items_in_batch if num_items_in_batch is not None else weighted_target_count(inputs)
            loss = weighted_causal_loss(outputs.logits, labels, inputs["target_weight"], total)
            return (loss, outputs) if return_outputs else loss

    return WeightedSFTTrainer


def training_rows(rows, settings):
    return [{"prompt": prompt_for(r["expression"], settings.prompt), "answer": int(r["answer"]),
             "train_id": r["id"], "difficulty": r["difficulty"]} for r in rows]


def prefix_continuations(model, tokenizer, settings, expression, prefix, seed):
    """Sample suffixes with the current adapter, inside an isolated training-only RNG context."""
    import torch

    message = tokenizer.apply_chat_template(prompt_for(expression, settings.prompt), tokenize=False,
                                            add_generation_prompt=True)
    inputs = tokenizer(message + prefix + "\n", add_special_tokens=False, return_tensors="pt").to(model.device)
    training = model.training
    try:
        with torch.random.fork_rng(devices=[model.device]), torch.inference_mode():
            torch.manual_seed(seed)
            model.eval()
            tokens = model.generate(**inputs, max_new_tokens=settings.training_tokens, do_sample=True,
                                    temperature=settings.temperature, top_k=0, top_p=1.0,
                                    num_return_sequences=4, pad_token_id=tokenizer.pad_token_id, use_cache=True)
            return tokenizer.batch_decode(tokens[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    finally:
        model.train(training)


def grpo_trainer(model, tokenizer, rows, settings, common, callbacks, step_arm=None, standalone=None, schedule=None, order_seed=None, use_branch_credit=False):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    items = training_rows(rows, settings)
    if step_arm:
        for item, row in zip(items, rows, strict=True):
            item["expression"] = row["expression"]
    longest = max(len(tokenizer.apply_chat_template(x["prompt"], tokenize=True, add_generation_prompt=True))
                  for x in items)
    if longest > settings.max_prompt_length:
        raise ValueError(f"A {longest}-token prompt would be truncated at {settings.max_prompt_length}")
    tracker = TrainingGroups(items, settings, common["seed"])
    if step_arm:
        tracker.step_arm = STEP_ARMS[step_arm]
        tracker.standalone = standalone
        tracker.prefix_sampler = lambda expr, line, index: prefix_continuations(
            model, tokenizer, settings, expr, line, common["seed"] + 100000 + index)
    config = GRPOConfig(
        **{**common, "warmup_steps": settings.warmup_steps}, per_device_train_batch_size=settings.microbatch,
        max_steps=settings.steps,
        learning_rate=settings.lr, gradient_accumulation_steps=settings.accumulation,
        lr_scheduler_type=settings.scheduler, optim=settings.optimizer, num_generations=settings.group_size,
        max_prompt_length=settings.max_prompt_length, max_completion_length=settings.training_tokens,
        temperature=settings.temperature, top_p=1.0, top_k=None, beta=settings.beta,
        loss_type=settings.loss_type, epsilon_high=settings.epsilon_high, scale_rewards=settings.scale_rewards,
        mask_truncated_completions=settings.mask_truncated, num_iterations=1, use_vllm=False,
        remove_unused_columns=False,
    )
    if config.world_size != 1:
        raise ValueError("These recipes use one GPU per run")
    if config.generation_batch_size != settings.microbatch * settings.accumulation:
        raise ValueError("Each optimizer update must generate exactly one batch of completions")

    class ScheduledGRPOTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            # Select at rollout time, after the previous rewards, independent of DataLoader prefetch.
            if schedule is None:
                chosen = tracker.next_inputs(self.state.global_step)
            else:
                chosen = [tracker.by_id[key] for key in schedule[self.state.global_step]
                          for _ in range(settings.group_size)]
            if len(chosen) != len(inputs):
                raise ValueError("Scheduled and TRL generation batch sizes differ")
            return super()._generate_and_score_completions(chosen)

    trainer_type = GRPOTrainer if settings.sampling == "shuffled" and schedule is None else ScheduledGRPOTrainer
    if settings.sampling == "shuffled":
        trainer_type = full_chunks(trainer_type, order_seed)
    if use_branch_credit:
        from branch_credit import branch_trainer
        trainer_type = branch_trainer(trainer_type, tracker)
    if settings.beta == 0:
        trainer_type = kl_monitored(trainer_type)
    trainer = trainer_type(model=model, args=config, processing_class=tokenizer,
                           reward_funcs=tracker.score, train_dataset=Dataset.from_list(items),
                           callbacks=callbacks)
    return trainer, tracker


def full_chunk_sampler(**kwargs):
    """TRL's RepeatSampler with a length that counts only the prompts it actually yields.

    TRL 0.18.1 drops a final incomplete set of prompts in each pass but still counts it, so for a pool that is not
    a multiple of the prompts per update transformers plans too few passes and can stop before `max_steps`. With
    the exact length every pass gives `pool // prompts_per_step` updates.
    """
    from trl.trainer.grpo_trainer import RepeatSampler

    class FullChunkSampler(RepeatSampler):
        def __len__(self):
            whole = self.num_samples // self.batch_size * self.batch_size
            return whole * self.mini_repeat_count * self.repeat_count

    return FullChunkSampler(**kwargs)


def full_chunks(trainer_type, order_seed=None):
    class FullChunkTrainer(trainer_type):
        def _get_train_sampler(self, dataset=None):
            # Same arguments as GRPOTrainer._get_train_sampler in TRL 0.18.1.
            return full_chunk_sampler(
                data_source=self.train_dataset if dataset is None else dataset,
                mini_repeat_count=self.num_generations,
                batch_size=self.args.generation_batch_size // self.num_generations,
                repeat_count=self.num_iterations * self.args.steps_per_generation,
                shuffle=self.shuffle_dataset, seed=self.args.seed if order_seed is None else order_seed)

    return FullChunkTrainer


def kl_monitored(trainer_type):
    """With beta 0, TRL skips the reference pass and logs no KL. Log it on one microbatch per update."""
    import torch

    class KLMonitoredTrainer(trainer_type):
        def _get_per_token_logps(self, *args, **kwargs):
            logps = super()._get_per_token_logps(*args, **kwargs)
            self._latest_logps = logps.detach()
            return logps

        def _compute_loss(self, model, inputs):
            loss = super()._compute_loss(model, inputs)
            if (self._step - 1) % self.args.steps_per_generation == 0:
                policy = self._latest_logps
                ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
                mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
                with torch.no_grad(), self.accelerator.unwrap_model(self.model).disable_adapter():
                    reference = self._get_per_token_logps(self.model, ids, mask, inputs["completion_ids"].size(1),
                                                          batch_size=KL_CHUNK)
                kl = masked_kl(policy, reference, inputs["completion_mask"])  # TRL's k3 estimator for beta > 0.
                if kl is not None:
                    self._metrics["train"]["kl"].append(kl)
            return loss

    return KLMonitoredTrainer


def save_tokenizer(tokenizer, target):
    pending = Path(mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    tokenizer.save_pretrained(pending)
    pending.rename(target)


def save_adapter(model, tokenizer, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    pending = Path(mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    model.save_pretrained(pending, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(pending)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if (pending / name).stat().st_size == 0:
            raise ValueError(f"Empty adapter file {name}")
    pending.rename(target)


def check_excluded(ids, holdout, settings):
    """Enforce holdout isolation on development pools and exclude prompt-example training IDs."""
    id_set = set(ids)
    if settings.pool not in ("all", *FULL_MAIN_POOLS) and (holdout & id_set):
        raise ValueError("The training questions include holdout questions")
    prompt_leaked = prompt_excluded_ids(settings.prompt) & id_set
    if prompt_leaked:
        raise ValueError(f"Prompt example IDs {sorted(prompt_leaked)} cannot appear in the {settings.prompt} training set")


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
    holdout = set(holdout_ids(rows))
    step_arm = getattr(args, "step_arm", None)
    standalone = None
    if args.task in STEP_TASKS:
        if step_arm not in STEP_ARMS:
            raise ValueError("Missing reward arm")
        ids, standalone = step_pool(rows, args.seed)
        rows = [r for r in rows if r["id"] in ids]
    if args.pool:
        chosen = json.loads(args.pool.read_text())
        if settings.pool == "all" or len(set(chosen)) != len(chosen) or not set(chosen) <= {r["id"] for r in rows}:
            raise ValueError(f"Invalid training pool for {args.task}")
        check_excluded(chosen, holdout, settings)
        rows = [row for row in rows if row["id"] in set(chosen)]
    elif settings.pool != "all" and args.stage == "grpo":
        raise ValueError(f"{args.task} trains only on a supplied pool outside the holdout")
    else:
        prompt_excluded = prompt_excluded_ids(settings.prompt)
        if prompt_excluded:
            rows = [row for row in rows if row["id"] not in prompt_excluded]
    if args.task in REFERENCE_REWARD_TASKS and args.stage == "grpo":
        expected_rows = 1800 if settings.pool in FULL_MAIN_POOLS else 1500
        if step_arm != "reference" or len(rows) != expected_rows:
            raise ValueError(f"{args.task} requires the unchanged final-answer reward and {expected_rows:,} training questions")
        standalone = {}
    if args.task in MAIN_REWARD_ARMS:
        if (args.adapter or args.stage != "grpo" or step_arm not in MAIN_REWARD_ARMS[args.task]
                or len(rows) != 1500 or settings.pool != "outside_holdout"):
            raise ValueError("A T21 reward comparison requires the fresh base and the full non-holdout pool")
        standalone = {r["expression"]: int(r["answer"]) for r in rows if first_operation(r["expression"]) is None}
    if args.task in MAIN_REWARD_ARMS or args.task in REFERENCE_REWARD_TASKS:
        digest = sha256()
        for name, parameter in sorted(model.named_parameters()):
            if parameter.requires_grad:
                digest.update(name.encode() + b"\x00")
                digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        initialization = digest.hexdigest()
    if settings.pool in TWO_STAGE_POOLS and args.stage == "grpo":
        # Each filtered stage runs the update count the workflow assigns, cycling over its pool.
        if args.stage_steps is None or args.stage_steps < 1 or len(rows) < settings.prompts_per_step:
            raise ValueError(f"A {args.task} stage needs positive --stage-steps and at least one full update of questions")
        settings = replace(settings, steps=args.stage_steps)
    else:
        settings = fit_to_pool(settings, len(rows))
    args.logs.mkdir(parents=True, exist_ok=True)
    common = dict(output_dir=str(args.output.parent / f"trainer-{args.stage}"),
                  seed=args.seed, fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="no",
                  logging_steps=5, report_to="none", warmup_steps=0)

    class DriveHistory(TrainerCallback):
        def on_log(self, args_, state, control, logs=None, **kwargs):
            with (args.logs / "history.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

    class Checkpoints(TrainerCallback):
        def on_step_end(self, args_, state, control, **kwargs):
            if state.global_step in getattr(args, "snapshot_steps", ()):
                save_adapter(model, None, args.output.parent / "snapshots" / f"step-{state.global_step:04d}")
            if settings.save_every and (state.global_step % settings.save_every == 0 or state.global_step == settings.steps):
                save_adapter(model, None, args.output / f"step-{state.global_step:04d}")

    tracker = None
    callbacks = [DriveHistory()]
    if args.stage == "sft":
        sft = dict(SFT_SETTINGS[args.task])
        if args.task in RECIPE_SFT_EPOCHS:
            sft["epochs"] = settings.sft_epochs
        if args.task == "T29":
            selected = json.loads(args.sft_data.read_text())
            ids = selected["shared_uniform"] + selected["arm_specific"]
            by_id = {r["id"]: r for r in rows}
            if len(ids) != 480 or len(set(ids)) != 480 or not set(ids) <= by_id.keys():
                raise ValueError("T29 needs 480 distinct supplied training IDs")
            rows = [by_id[i] for i in ids]
        if WARM_STARTS[args.task] in ("answer_sft", "continued_sft"):
            pairs = [(row["expression"], f"FINAL: {int(row['answer'])}") for row in rows]
        else:
            data = [json.loads(line) for line in args.sft_data.read_text().splitlines()]
            if not data:
                raise ValueError("The SFT set is empty")
            check_excluded([item["id"] for item in data], holdout, settings)
            pairs = [(item["expression"], item["completion"]) for item in data]
        digit_weighted = bool(sft.get("addition_digit_weights"))
        if digit_weighted and "two_operation_target_weight" in sft:
            raise ValueError("Per-token digit weights and per-example weights cannot be combined")
        if digit_weighted:
            from script_traces import addition_digit_weights
        examples = [sft_example(tokenizer, prompt_for(expression, settings.prompt), target,
                                addition_digit_weights(target) if digit_weighted else None)
                    for expression, target in pairs]
        weighted = "two_operation_target_weight" in sft or digit_weighted
        if "two_operation_target_weight" in sft:
            for example, (expression, _) in zip(examples, pairs, strict=True):
                example["target_weight"] = sft["two_operation_target_weight"] if template_of(expression) in TEMPLATES[3:] else 1
        samples = Dataset.from_list(examples)
        expected = sft["epochs"] * math.ceil(math.ceil(len(samples) / sft["microbatch"]) / sft["accumulation"])
        # Warm-up and weight decay from the task's SFT settings (0 for every task before T135).
        sft_common = {**common, "warmup_steps": sft.get("warmup_steps", 0), "weight_decay": sft.get("weight_decay", 0.0)}
        config = TrainingArguments(**sft_common, per_device_train_batch_size=sft["microbatch"],
                                   num_train_epochs=sft["epochs"], learning_rate=sft["lr"],
                                   gradient_accumulation_steps=sft["accumulation"],
                                   lr_scheduler_type=sft["scheduler"], optim=sft["optimizer"])
        trainer_type = Trainer
        if weighted:
            config.remove_unused_columns = False
            trainer_type = weighted_sft_trainer(Trainer)
        trainer = trainer_type(model=model, args=config, processing_class=tokenizer, train_dataset=samples,
                          data_collator=partial(sft_batch, pad_id=tokenizer.pad_token_id),
                          callbacks=callbacks)
        if weighted:
            # The custom loss already divides by target mass across the full accumulation window.
            trainer.model_accepts_loss_kwargs = True
    else:
        expected = settings.steps
        if settings.save_every or getattr(args, "snapshot_steps", ()):
            callbacks.append(Checkpoints())
        schedule = None
        if args.task in SCHEDULED_GRPO_TASKS:
            schedule = json.loads((args.pool.parent / "prompt-schedule.json").read_text())
            allowed = set(chosen)
            if len(schedule) != expected or any(len(b) != 8 or len(set(b)) != 8 or not set(b) <= allowed for b in schedule):
                raise ValueError(f"Invalid {args.task} prompt schedule")
        trainer, tracker = grpo_trainer(model, tokenizer, rows, settings, common, callbacks, step_arm, standalone,
                                       schedule, 42 if args.task == "T41" else None)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train()
    stats = {"stage": args.stage, "task": args.task, "steps": trainer.state.global_step, "seed": args.seed,
             "trainable_parameters": count, "gpu": torch.cuda.get_device_name(),
             "precision": "bf16" if bf16 else "fp16",
             "seconds": time.monotonic() - start, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
             "prompt": settings.prompt}
    if args.task in MAIN_REWARD_ARMS or args.task in REFERENCE_REWARD_TASKS:
        stats.update(reward_arm=step_arm, initial_adapter_sha256=initialization)
    if args.stage == "sft":
        stats.update(examples=len(samples), learning_rate=SFT_SETTINGS[args.task]["lr"])
        if weighted:
            stats["normalization"] = "weighted shifted target tokens per effective batch"
        if digit_weighted:
            from script_traces import DIGIT_WEIGHT
            stats.update(digit_weight=DIGIT_WEIGHT,
                         weighted_target_tokens=sum(sum(w > 1 for w in e["target_weight"]) for e in examples))
        if "two_operation_target_weight" in sft:
            stats["examples_by_target_weight"] = {str(w): sum(e["target_weight"] == w for e in examples)
                                                 for w in (1, sft["two_operation_target_weight"])}
    else:
        stats.update(pool_size=len(rows), learning_rate=settings.lr)
    if stats["steps"] != expected:
        raise RuntimeError(f"Incomplete training stage: {stats['steps']} optimizer steps")
    if tracker is not None:
        stats.update(tracker.summary())
        if stats["sampled_completions"] != settings.steps * settings.microbatch * settings.accumulation:
            raise RuntimeError("Recorded generation budget differs from the recipe")
        with (args.logs / "groups.jsonl").open("w") as stream:
            for record in tracker.records:
                stream.write(json.dumps(record) + "\n")
    write_json(args.logs / "history.json", trainer.state.log_history)
    if args.stage == "grpo" and settings.save_every:
        stats["checkpoints"] = sorted(p.name for p in args.output.glob("step-*"))
        if f"step-{settings.steps:04d}" not in stats["checkpoints"]:
            raise RuntimeError("The final update was not saved")
        save_tokenizer(tokenizer, args.output / "tokenizer")  # Copied beside the selected checkpoint.
    else:
        save_adapter(model, tokenizer, args.output)
    write_json(args.logs / "stats.json", stats)
    print(json.dumps(stats, indent=2), flush=True)


def predict(args, *, rows=None, render_prompt=None):
    import torch
    from peft import PeftModel

    model, tok = load_model(args.dtype)
    ends = model.generation_config.eos_token_id
    ends = set(ends if isinstance(ends, list) else [ends])
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    if rows is None:
        rows = split_rows(args.kit, args.split)
    if render_prompt is None:
        render_prompt = prompt_for
    template = args.prompt
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out, args.output.with_suffix(".jsonl").open("w") as traces:
        writer = csv.DictWriter(out, fieldnames=["id", "answer"])
        writer.writeheader()
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            prompts = [tok.apply_chat_template(render_prompt(r["expression"], template),
                                               tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                # Without --repetition-penalty the model's generation_config applies (Qwen2.5: 1.1), as in every
                # earlier export; Q29 decodes the same adapter with 1.0 and 1.1 to measure that setting.
                penalty = {} if args.repetition_penalty is None else {"repetition_penalty": args.repetition_penalty}
                ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
                                     num_return_sequences=1, pad_token_id=tok.pad_token_id,
                                     use_cache=True, **penalty)
            generated = ids[:, inputs["input_ids"].shape[1]:]
            texts = tok.batch_decode(generated, skip_special_tokens=True)
            for row, completion, tokens in zip(batch, texts, generated.tolist(), strict=True):
                answer = parse_answer(completion)
                length, finished = completion_length(tokens, ends)
                writer.writerow({"id": row["id"], "answer": answer})
                traces.write(json.dumps({"id": row["id"], "completion": completion, "prediction": answer,
                                         "tokens": length, "finished": finished}) + "\n")
    penalty = "" if args.repetition_penalty is None else f", repetition penalty {args.repetition_penalty}"
    print(f"Saved {len(rows)} greedy predictions ({args.dtype}, {args.max_new_tokens} new tokens{penalty}) "
          f"to {args.output}", flush=True)


def sample(args):
    """Sample completions of training (or, for Q32, validation) questions with the GRPO rollout settings (TRL 0.18.1
    generation config)."""
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed

    set_seed(args.seed)
    model, tok = load_model("auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.requires_grad_(False)
    rows = read_rows(args.kit / f"{args.sample_split}.csv")
    if args.pool:
        chosen = set(json.loads(args.pool.read_text()))
        rows = [row for row in rows if row["id"] in chosen]
    config = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=True, pad_token_id=tok.pad_token_id,
                              bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                              temperature=args.temperature, top_p=1.0, top_k=None, min_p=None,
                              repetition_penalty=1.0)
    template = args.prompt
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "completions.jsonl"
    pending = target.with_suffix(".jsonl.tmp")
    per_call = min(SAMPLE_PROMPTS, max(1, SAMPLE_SEQUENCES // args.samples))
    with pending.open("w") as stream:
        for start in range(0, len(rows), per_call):
            batch = rows[start:start + per_call]
            prompts = [tok.apply_chat_template(prompt_for(r["expression"], template), tokenize=False,
                                               add_generation_prompt=True) for r in batch for _ in range(args.samples)]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, generation_config=config)
            generated = ids[:, inputs["input_ids"].shape[1]:]
            texts = tok.batch_decode(generated, skip_special_tokens=True)
            for index, (text, tokens) in enumerate(zip(texts, generated.tolist(), strict=True)):
                row = batch[index // args.samples]
                answer = parse_answer(text)
                length, finished = completion_length(tokens, {tok.eos_token_id})
                stream.write(json.dumps({"id": row["id"], "sample": index % args.samples, "completion": text,
                                         "prediction": answer,
                                         "correct": answer != INVALID and answer == int(row["answer"]),
                                         "tokens": length, "finished": finished}) + "\n")
            done = min(start + per_call, len(rows))
            if done == len(rows) or done % (10 * per_call) == 0:
                print(f"Sampled {done}/{len(rows)} questions", flush=True)
    pending.replace(target)
    print(f"Saved {args.samples} samples per question to {target}", flush=True)


PREDICTION_PROMPTS = (*PROMPT_TEMPLATES, "one_intermediate")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo", "predict", "sample"])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--task", default="T00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parameters", type=json.loads, help="Numerical overrides for this training variant")
    parser.add_argument("--split", choices=["train", "validation", "test", "holdout"], default="validation")
    parser.add_argument("--prompt", choices=PREDICTION_PROMPTS, default="starter",
                        help="Prompt template for prediction and sampling; training reads it from the recipe")
    parser.add_argument("--snapshot-steps", type=int, nargs="+", default=[])
    parser.add_argument("--stage-steps", type=int)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--step-arm", choices=("reference", "binary", "exact", "order", "provided-label", "prefix-four", "units-digit"))
    parser.add_argument("--sft-data", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repetition-penalty", type=float,
                        help="Greedy decoding's repetition penalty; omitted, the model's generation_config applies")
    parser.add_argument("--dtype", choices=DTYPES, default="auto")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sample-split", choices=["train", "validation"], default="train")  # Q32 samples validation
    args = parser.parse_args()
    root = drive_results().resolve()
    area = "evaluations" if args.stage in ("predict", "sample") else "checkpoints"
    if not args.output.resolve().is_relative_to(root / area):
        parser.error(f"Output must be under the mounted Drive {area} directory")
    if args.adapter and not args.adapter.resolve().is_relative_to(root / "checkpoints"):
        parser.error("Read trained adapters from the mounted Project 2 checkpoints directory")
    for given in (args.pool, args.sft_data):
        if given and not given.resolve().is_relative_to(root / "configs"):
            parser.error("Read training pools and SFT sets from the run's Drive configuration")
    if not 0 < args.max_new_tokens <= 128:
        parser.error("The course allows at most 128 new tokens")
    if args.stage == "predict":
        predict(args)
    elif args.stage == "sample":
        if args.samples < 1:
            parser.error("Request at least one sample per question")
        sample(args)
    else:
        if not args.logs or not args.logs.resolve().is_relative_to(root / "logs"):
            parser.error("Training logs must use the mounted Drive logs directory")
        if args.stage == "sft":
            if args.task not in WARM_STARTS or bool(args.adapter) != (args.task == "T29"):
                parser.error("Only T29 SFT continues a saved adapter")
            if bool(args.sft_data) != (WARM_STARTS.get(args.task) in ("rft_sft", "continued_sft", "trace_sft")):
                parser.error("RFT and continued-SFT tasks require a saved supervised example selection")
        problem = grpo_start_error(args.stage, args.task, args.adapter)
        if problem:
            parser.error(problem)
        if args.stage_steps is not None:
            if args.task not in TWO_STAGE_TASKS or args.stage != "grpo":
                parser.error(f"Only two-stage focused GRPO tasks ({', '.join(TWO_STAGE_TASKS)}) take --stage-steps")
            if args.stage_steps < 1:
                parser.error("--stage-steps must be a positive integer")
        train(args)


# Tasks whose GRPO continues a saved adapter: warm starts, step tasks, T41/T42, focused replays and SFT continuations.
SAVED_ADAPTER_GRPO = (*WARM_STARTS, *STEP_TASKS, "T41", "T42", *FOCUSED_REPLAY_TASKS, *SFT_CONTINUATIONS)


def grpo_start_error(stage, task, adapter):
    """Why a GRPO stage may not start as requested, or None. Two-stage tasks may also continue their first stage."""
    if stage != "grpo":
        return None
    if task in SAVED_ADAPTER_GRPO and not adapter:
        return f"{task} GRPO starts from its saved adapter"
    if adapter and task not in (*SAVED_ADAPTER_GRPO, *TWO_STAGE_TASKS):
        return "This training task must start from the frozen base"
    return None


if __name__ == "__main__":
    main()
