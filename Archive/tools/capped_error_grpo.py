"""T62. Final-answer-only GRPO with distance feedback on all-wrong target groups."""
import gc
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from group_recipes import allocate_run, recipe, template_of
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer

PARENT = "12-05-17-30_C_sft-grpo-T56-fromT48-equations"
SOURCE = "step-0100"
SOURCE_HASHES = {
    "adapter_model.safetensors": "7bed763c9bb06d2cdbbf7daa5986933be02c5c331636ab20e2757980fcbe227f",
    "adapter_config.json": "0da756273f6767829fd3b776a8071722eb6e0c11c758862269539c8e65bf0b25",
}
SCHEDULE_RUN = "12-05-18-26_D_grpo-reward-sampling-T57-fromT56-product"
SCHEDULE_HASH = "7bb93e14305fd7cc38169cbda31e341d27dbd8e6dedf2d1c9ed8b0990dac07de"
HARD = "DD * DD - DD"
STEPS = 75
G = 8
CAP = 100
WEIGHT = 0.25


def group_rewards(arm, target, predictions, gold):
    """Input consists exclusively of parsed final integers and a supplied final label."""
    exact = [float(value == gold) for value in predictions]
    shaped = arm == "capped" and target and not any(exact)
    if not shaped:
        return exact, False
    rewards = [-1.0 if value == INVALID else -min(abs(value - gold), CAP) / CAP for value in predictions]
    return rewards, True


def scale_advantages(advantages, rewards, shaped):
    """Check TRL's group boundaries, then downweight the normalized shaped groups."""
    import torch
    raw = advantages.new_tensor(rewards)
    normalized = (raw - raw.mean(dim=1, keepdim=True)) / (raw.std(dim=1, keepdim=True) + 1e-4)
    if not torch.allclose(advantages, normalized.flatten(), atol=2e-5, rtol=2e-5):
        raise RuntimeError("Unexpected advantage normalization or rollout order")
    weights = advantages.new_tensor([WEIGHT if active else 1.0 for active in shaped])
    return advantages * weights.repeat_interleave(G)


def run(kit):
    import baseline
    import torch
    from datasets import Dataset
    from group_model import build_adapter, full_chunks, load_model, predict, save_adapter
    from huggingface_hub import snapshot_download
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("T62 requires one NVIDIA L4")
    root = drive_results()
    source = root / "checkpoints" / PARENT / SOURCE
    configs = root / "configs"
    parent = json.loads((configs / PARENT / "run.json").read_bytes())
    prompt = parent["prompt"]
    if parent["selected"] != SOURCE or sha256(prompt.encode()).hexdigest() != "40588699ac2095a7eab5f008cbc2404253c06f9f3456daabbfb8d2f7376d6090":
        raise ValueError("Unexpected parent selection or original prompt")
    raw_ids = (configs / PARENT / "training_ids.json").read_bytes()
    if sha256(raw_ids).hexdigest() != "92bbf4ee9c7d9d25244faaa66736b13ef5ae4ca75ed1d79d22101e744e4ad791":
        raise ValueError("Unexpected training pool")
    allowed = set(json.loads(raw_ids))
    gold = {r["expression"]: int(r["answer"]) for r in read_rows(kit / "train.csv") if r["id"] in allowed}
    if len(gold) != 1500 or set(gold).intersection(r["expression"] for r in split_rows(kit, "holdout")):
        raise ValueError("Unexpected training/holdout split")
    schedule_bytes = (configs / SCHEDULE_RUN / "schedule.json").read_bytes()
    if sha256(schedule_bytes).hexdigest() != SCHEDULE_HASH:
        raise ValueError("T57 question schedule differs")
    schedule = json.loads(schedule_bytes)
    if len(schedule) != STEPS or any(len(set(batch)) != G or len(batch) != G or
            any(q not in gold for q in batch) or sum(template_of(q) == HARD for q in batch) != 4 for batch in schedule):
        raise ValueError("Invalid matched question schedule")
    if adapter_hashes(source) != SOURCE_HASHES:
        raise ValueError("Unexpected starting weights")
    baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION, local_files_only=True)
    if list(configs.glob("*_D_grpo-reward-sampling-T62-fromT56-capped-error/run.json")):
        raise FileExistsError("Inspect the existing T62 run before retrying")

    cfg = allocate_run(configs, "D_grpo-reward-sampling", "T62", "T56", notebook_feature="capped-error")
    rid = cfg.name
    Path("/content/t60-run-id.txt").write_text(rid)
    log_dir = root / "logs" / rid
    log_dir.mkdir(parents=True, exist_ok=True)
    (cfg / "schedule.json").write_bytes(schedule_bytes)
    state = dict(run_id=rid, source_run=PARENT, source_checkpoint=SOURCE, source_hashes=SOURCE_HASHES,
                 schedule_sha256=SCHEDULE_HASH, gpu="NVIDIA L4", seed=SEED, base_revision=BASE_REVISION,
                 prompt=prompt, steps=STEPS, sft_steps=0, group_size=G, loss_type="bnpo", lr=1e-5, beta=0,
                 temperature=1.0, max_new_tokens=128, cap=CAP, shaped_group_weight=WEIGHT, metrics={}, fit={})

    def status(stage, **fields):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(cfg / "run.json", state)
        print(rid, stage, fields, flush=True)

    def messages(expression, template=None):
        return [{"role": "user", "content": prompt.format(expression=expression)}]

    items = {q: dict(prompt=messages(q), expression=q) for q in sorted(gold)}

    def endpoint(arm):
        return root / "checkpoints" / rid / arm / "step-0075"

    def fit(arm):
        if adapter_hashes(source) != SOURCE_HASHES:
            raise RuntimeError("Parent weights changed")
        set_seed(SEED)
        base, tok = load_model()
        model, count = build_adapter(base, recipe("T48"), source)
        if count != 549888:
            raise ValueError("Unexpected trainable parameter count")
        model.config.use_cache = False
        latest = []
        first_finals = []
        group_log = log_dir / (arm + "-groups.jsonl")

        def reward(completions, expression, **kwargs):
            # The course parser extracts one final integer. No work-line parsing.
            if len(expression) != G * G or len(completions) != len(expression):
                raise ValueError("Unexpected GRPO rollout batch")
            latest.clear()
            for start in range(0, len(expression), G):
                q = expression[start]
                if any(s != q for s in expression[start:start + G]):
                    raise ValueError("A GRPO group mixed expressions")
                finals = [parse_answer(c[0]["content"]) for c in completions[start:start + G]]
                values, shaped = group_rewards(arm, template_of(q) == HARD, finals, gold[q])
                latest.append(dict(expression=q, final_answers=finals, rewards=values, shaped=shaped))
            return [v for group in latest for v in group["rewards"]]

        class MatchedTrainer(full_chunks(GRPOTrainer, SEED)):
            def _generate_and_score_completions(self, inputs):
                step = self.state.global_step
                questions = schedule[step]
                batch = [items[q] for q in questions for _ in range(G)]
                if len(inputs) != len(batch):
                    raise ValueError("Unexpected input batch size")
                latest.clear()
                scored = super()._generate_and_score_completions(batch)
                if [r["expression"] for r in latest] != questions:
                    raise ValueError("Reward callback order differs from the stored schedule")
                scored["advantages"] = scale_advantages(scored["advantages"],
                    [r["rewards"] for r in latest], [r["shaped"] for r in latest])
                if step == 0:
                    first_finals.extend(r["final_answers"] for r in latest)
                with group_log.open("a") as out:
                    for r in latest:
                        out.write(json.dumps(dict(step=step + 1, **r)) + "\n")
                return scored

        class Monitor(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                with (log_dir / (arm + "-training.jsonl")).open("a") as out:
                    out.write(json.dumps(dict(step=state.global_step, **(logs or {}))) + "\n")

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step % 25 == 0:
                    save_adapter(model, tok, root / "checkpoints" / rid / arm / f"step-{state.global_step:04d}")
                    status("training " + arm, update=state.global_step)

        args = GRPOConfig(**dict(common_args(), output_dir="/content/t60-" + arm),
                          per_device_train_batch_size=16, gradient_accumulation_steps=4, max_steps=STEPS,
                          num_generations=G, learning_rate=1e-5, lr_scheduler_type="linear", optim="adamw_torch",
                          temperature=1.0, top_p=1.0, top_k=None, beta=0, max_prompt_length=256,
                          max_completion_length=128, loss_type="bnpo", epsilon_high=0.28, scale_rewards=True,
                          mask_truncated_completions=False, num_iterations=1, use_vllm=False, remove_unused_columns=False)
        trainer = MatchedTrainer(model=model, args=args, processing_class=tok,
                                 reward_funcs=reward, train_dataset=Dataset.from_list(list(items.values())), callbacks=[Monitor()])
        status("training " + arm, update=0)
        start = monotonic()
        trainer.train()
        state["fit"][arm] = dict(seconds=monotonic() - start, steps=trainer.state.global_step,
                                 parameters=count, hashes=adapter_hashes(endpoint(arm)))
        if trainer.state.global_step != STEPS:
            raise RuntimeError("Incomplete training")
        return first_finals

    def evaluate(split, arm):
        path = root / "evaluations" / split / rid / arm / "predictions.csv"
        status("evaluating " + split + " " + arm)
        predict(SimpleNamespace(dtype="auto", kit=kit, adapter=endpoint(arm), split=split,
                                prompt="standard", output=path, max_new_tokens=128), render_prompt=messages)
        metrics = audit_predictions(kit, split, path)
        state["metrics"].setdefault(split, {})[arm] = metrics
        write_json(path.with_name("metrics.json"), metrics)
        total, hard = metrics["all"]["correct"], metrics["templates"][HARD]["correct"]
        status("scored " + split + " " + arm, last_correct=total, last_hard=hard)
        return total, hard

    try:
        initial, scores = {}, {}
        status("verified inputs")
        for arm in ("control", "capped"):
            initial[arm] = fit(arm)
            gc.collect()
            torch.cuda.empty_cache()
            scores[arm] = evaluate("holdout", arm)
            gc.collect()
            torch.cuda.empty_cache()
        if initial["control"] != initial["capped"] or len(initial["control"]) != G:
            raise RuntimeError("The two arms did not start with the same sampled finals")
        if adapter_hashes(source) != SOURCE_HASHES:
            raise RuntimeError("Parent changed during training")
        state["advance_capped"] = scores["capped"][1] > max(30, scores["control"][1]) and scores["capped"][0] >= 277
        if state["advance_capped"]:
            evaluate("validation", "capped")
        status("complete")
    except Exception as exc:
        status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
