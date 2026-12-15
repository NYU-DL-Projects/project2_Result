"""GRPO with a registered sequence of repeated or mixed original training expressions."""
import json
from time import monotonic

from pooled_schedule import ScheduledSampler
from reward import parse_answer
from soft_gate_pilot import adapter_hashes, common_args, recipe


def train_scheduled(source, endpoint, rows, log, report, correct_work_reward, *, updates, render_prompt,
                    train_seed, max_prompt_length, reward_fn, trainer_wrapper, scheduled_questions):
    import torch
    from datasets import Dataset
    from group_model import build_adapter, load_model, save_adapter
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    labels = {row["expression"]: int(row["answer"]) for row in rows}
    if (len(scheduled_questions) != updates or any(len(batch) != 4 for batch in scheduled_questions)
            or {q for batch in scheduled_questions for q in batch} != set(labels)):
        raise ValueError("The registered schedule must cover the original training panel")
    set_seed(train_seed)
    base, tokenizer = load_model()
    model, parameters = build_adapter(base, recipe("T35"), source)
    if parameters != 549888:
        raise ValueError("Unexpected trainable parameter count")
    model.config.use_cache = False
    dataset = Dataset.from_list([dict(prompt=render_prompt(q), expression=q) for q in labels])
    batch_records = []
    generated = 0

    def reward(completions, expression, **kwargs):
        nonlocal generated
        expected = scheduled_questions[generated]
        if expression != [q for q in expected for _ in range(8)] or len(completions) != 32:
            raise ValueError("The L4 rollout differs from the registered question order")
        generated += 1
        batch_records.clear()
        values = []
        for i, q in enumerate(expected):
            texts = [c[0]["content"] for c in completions[8*i:8*i+8]]
            rewards = [reward_fn(q, t, labels[q], correct_work_reward) for t in texts]
            hits = sum(parse_answer(t) == labels[q] for t in texts)
            batch_records.append(dict(update=generated, expression=q, texts=texts, rewards=rewards,
                                      group_weight=1.0 if 0 < hits < 8 else .25))
            values.extend(rewards)
        return values

    class ScheduledGRPO(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            data = self.train_dataset if dataset is None else dataset
            if self.num_generations != 8 or self.args.generation_batch_size != 32:
                raise ValueError("Each optimizer update must use 32 completions")
            return ScheduledSampler(data["expression"], scheduled_questions,
                                    self.num_iterations * self.args.steps_per_generation)

        def _generate_and_score_completions(self, inputs):
            batch = super()._generate_and_score_completions(inputs)
            advantages = batch["advantages"]
            raw = advantages.new_tensor([r["rewards"] for r in batch_records])
            expected = (raw - raw.mean(1, keepdim=True)) / (raw.std(1, keepdim=True) + 1.e-4)
            if generated != self.state.global_step + 1 or not torch.allclose(
                    advantages, expected.flatten(), rtol=2e-5, atol=2e-5):
                raise ValueError("Unexpected GRPO update or within-eight normalization")
            scales = advantages.new_tensor([r["group_weight"] for r in batch_records])
            batch["advantages"] = advantages * scales.repeat_interleave(8)
            with log.open("a") as out:
                for record in batch_records:
                    out.write(json.dumps(record) + "\n")
            if generated % 5 == 0:
                report("training", groups_generated=4 * generated)
            return batch

    args = GRPOConfig(**dict(common_args(), seed=train_seed, data_seed=train_seed,
                             output_dir="/content/pooled-split-trainer"),
                      per_device_train_batch_size=16, gradient_accumulation_steps=2, max_steps=updates,
                      num_generations=8, learning_rate=1e-5, lr_scheduler_type="linear", optim="adamw_torch",
                      temperature=1., top_p=1., top_k=None, beta=0., max_prompt_length=max_prompt_length,
                      max_completion_length=128, loss_type="bnpo", epsilon_high=.28, scale_rewards=True,
                      mask_truncated_completions=False, num_iterations=1, use_vllm=False,
                      remove_unused_columns=False)
    trainer = trainer_wrapper(ScheduledGRPO)(model=model, args=args, processing_class=tokenizer,
                                             reward_funcs=reward, train_dataset=dataset)
    start = monotonic()
    trainer.train()
    if generated != updates or trainer.state.global_step != updates:
        raise RuntimeError("The planned optimizer updates did not finish")
    save_adapter(model, tokenizer, endpoint)
    return dict(seconds=monotonic()-start, parameters=parameters, updates=updates, hashes=adapter_hashes(endpoint))
