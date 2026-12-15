"""T57. Locate self-generated digits by syntax and assign them terminal outcome credit."""
import gc
import json
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from group_recipes import TEMPLATES, allocate_run, recipe, template_of
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import parse_answer

PARENT = "12-05-17-30_C_sft-grpo-T56-fromT48-equations"
SOURCE = "step-0100"
MODEL_HASH = "7bed763c9bb06d2cdbbf7daa5986933be02c5c331636ab20e2757980fcbe227f"
CONFIG_HASH = "0da756273f6767829fd3b776a8071722eb6e0c11c758862269539c8e65bf0b25"
PROMPT_HASH = "40588699ac2095a7eab5f008cbc2404253c06f9f3456daabbfb8d2f7376d6090"
SPLIT_HASH = "92bbf4ee9c7d9d25244faaa66736b13ef5ae4ca75ed1d79d22101e744e4ad791"
STEPS = 75
GROUP_SIZE = 8
FIRST_PRODUCT = re.compile(r"\A\s*[+-]?[0-9]+[ \t]*\*[ \t]*[+-]?[0-9]+[ \t]*=[ \t]*[+-]?([0-9]+)[ \t]*(?:\r?\n|\Z)")
BYTE_SPACES = str.maketrans({"Ġ": " ", "Ċ": "\n", "ĉ": "\t", "č": "\r"})


def product_positions(tokens):
    """Map the numeric field on the first line back to Qwen's original byte-level BPE tokens."""
    text = "".join(tokens).translate(BYTE_SPACES)
    match = FIRST_PRODUCT.match(text)
    if match is None:
        return []
    low, high = match.span(1)
    start = 0
    positions = []
    for i, token in enumerate(tokens):
        end = start + len(token)
        if low <= start and end <= high:
            positions.append(i)
        start = end
        if start >= high:
            break
    return positions


def token_weights(valid, field):
    length = valid.sum(dim=1, keepdim=True)
    marked = field.sum(dim=1, keepdim=True)
    return (1.0 + field.float()) * length / (length + marked).clamp_min(1)


def schedule_for(answers):
    rng = Random(SEED)
    def cycle(expressions):
        pool = sorted(expressions)
        if len(pool) < 4:
            raise ValueError("Each stratum needs at least four distinct expressions")
        while True:
            rng.shuffle(pool)
            yield from pool
    hard = {q for q in answers if template_of(q) == TEMPLATES[-1]}
    streams = (cycle(hard), cycle(set(answers) - hard))
    schedule = []
    for _ in range(STEPS):
        batch = []
        for stream in streams:
            group = []
            while len(group) < 4:
                question = next(stream)
                if question not in group:
                    group.append(question)
            batch.extend(group)
        rng.shuffle(batch)
        schedule.append(batch)
    return schedule


def run(kit):
    import baseline
    import torch
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from group_model import build_adapter, full_chunks, load_model, predict, save_adapter

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("T57 requires one NVIDIA L4")
    root = drive_results()
    source = root / "checkpoints" / PARENT / SOURCE
    hashes = adapter_hashes(source)
    assert hashes["adapter_model.safetensors"] == MODEL_HASH and hashes["adapter_config.json"] == CONFIG_HASH
    parent_dir = root / "configs" / PARENT
    parent = json.loads((parent_dir / "run.json").read_bytes())
    prompt = parent["prompt"]
    assert parent["selected"] == SOURCE and sha256(prompt.encode()).hexdigest() == PROMPT_HASH
    membership = (parent_dir / "training_ids.json").read_bytes()
    assert sha256(membership).hexdigest() == SPLIT_HASH
    allowed = set(json.loads(membership))
    answers = {r["expression"]: int(r["answer"]) for r in read_rows(kit/"train.csv") if r["id"] in allowed}
    assert len(answers) == len(allowed) == 1500
    assert not set(answers).intersection(row["expression"] for row in split_rows(kit, "holdout"))
    schedule = schedule_for(answers)

    def messages(expression, template=None):
        return [{"role":"user", "content":prompt.format(expression=expression)}]
    items = {q:dict(prompt=messages(q), answer=a) for q,a in sorted(answers.items())}
    if list((root/"configs").glob("*_D_grpo-reward-sampling-T57-fromT56-product*/run.json")):
        raise FileExistsError("A T57 run already exists. Inspect its progress before retrying.")
    cfg = allocate_run(root/"configs", "D_grpo-reward-sampling", "T57", "T56", notebook_feature="product")
    rid = cfg.name
    Path("/content/t57-run-id.txt").write_text(rid)
    log_dir = root/"logs"/rid
    log_dir.mkdir(parents=True,exist_ok=True)
    write_json(cfg/"schedule.json",schedule)
    state = dict(task="T57", from_task="T56", owner="H.W.", run_id=rid, source_run=PARENT, source_checkpoint=SOURCE,
                 source_hashes=hashes, gpu=torch.cuda.get_device_name(), prompt=prompt, steps=STEPS,
                 seed=SEED, lr=1e-5, beta=0, group_size=GROUP_SIZE, max_new_tokens=128, temperature=1.0,
                 base_revision=BASE_REVISION, split_sha256=SPLIT_HASH,
                 reward="course-parsed final equals supplied answer", selection="fixed endpoints; overall and hard must both exceed parent, prefer weighted only if both exceed control",
                 metrics={}, train_seconds={})
    def status(stage, **fields):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(cfg/"run.json",state)
        print(rid, stage, fields, flush=True)

    def fit(arm):
        set_seed(SEED)
        base, tok = load_model()
        model, count = build_adapter(base, recipe("T48"), source)
        assert count == 549888
        model.config.use_cache = False
        group_log = log_dir / (arm+"-groups.jsonl")
        def reward(completions, answer, **kwargs):
            return [float(parse_answer(row[0]["content"]) == int(gold)) for row,gold in zip(completions,answer,strict=True)]

        class ProductTrainer(full_chunks(GRPOTrainer, SEED)):
            def _generate_and_score_completions(self, inputs):
                questions = schedule[self.state.global_step]
                chosen = [items[q] for q in questions for _ in range(GROUP_SIZE)]
                assert len(inputs) == len(chosen)
                batch = super()._generate_and_score_completions(chosen)
                ids = batch["completion_ids"]
                valid = batch["completion_mask"]
                field = torch.zeros_like(valid,dtype=torch.bool)
                raw = ids.tolist()
                lengths = valid.sum(1).tolist()
                texts = tok.batch_decode(raw,skip_special_tokens=True)
                with group_log.open("a") as out:
                    for index,q in enumerate(questions):
                        begin = index*GROUP_SIZE
                        hard = template_of(q) == TEMPLATES[-1]
                        seen = hits = 0
                        for i in range(begin,begin+GROUP_SIZE):
                            hits += parse_answer(texts[i]) == answers[q]
                            if hard:
                                visible = raw[i][:lengths[i]]
                                # Qwen may append its end-of-turn token after the final text.
                                positions = product_positions(tok.convert_ids_to_tokens(visible))
                                field[i,positions] = True
                                seen += bool(positions)
                        out.write(json.dumps(dict(step=self.state.global_step+1,expression=q,correct=int(hits),marked=seen))+"\n")
                assert not (field & ~valid.bool()).any()
                batch["product_field"] = field
                return batch

            def _get_per_token_logps(self, *args, **kwargs):
                values = super()._get_per_token_logps(*args, **kwargs)
                weights = getattr(self, "_backward_weights", None)
                if weights is not None and values.requires_grad:
                    if weights.shape != values.shape:
                        raise RuntimeError("Token credit and policy log probabilities are misaligned")
                    self._hook_count += 1
                    values.register_hook(lambda gradient: gradient * weights.to(gradient.dtype))
                return values

            def _compute_loss(self, model, inputs):
                # With zero KL, this hook scales only the derivative of each sampled PPO term.
                # Forward loss values remain the stock TRL values used for comparison in the logs.
                self._backward_weights = token_weights(inputs["completion_mask"], inputs["product_field"]) if arm=="weighted" else None
                self._hook_count = 0
                try:
                    loss = super()._compute_loss(model,inputs)
                    if arm=="weighted" and self._hook_count != 1:
                        raise RuntimeError("Expected exactly one differentiable token-logp tensor")
                    return loss
                finally:
                    self._backward_weights = None

        class History(TrainerCallback):
            def on_log(self,args,state,control,logs=None,**kwargs):
                with (log_dir/(arm+"-training.jsonl")).open("a") as out:
                    out.write(json.dumps(dict(step=state.global_step,**(logs or {})))+"\n")
            def on_step_end(self,args,state,control,**kwargs):
                if state.global_step%25 == 0:
                    save_adapter(model,tok,root/"checkpoints"/rid/arm/f"step-{state.global_step:04d}")
                    status("training "+arm, update=state.global_step)

        common = dict(common_args(),output_dir="/content/t57-"+arm)
        args = GRPOConfig(**common,per_device_train_batch_size=16,gradient_accumulation_steps=4,
                          max_steps=STEPS,num_generations=GROUP_SIZE,learning_rate=1e-5,lr_scheduler_type="linear",
                          optim="adamw_torch",temperature=1.0,top_p=1.0,top_k=None,beta=0,
                          max_prompt_length=256,max_completion_length=128,loss_type="bnpo",epsilon_high=0.28,
                          scale_rewards=True,mask_truncated_completions=False,num_iterations=1,use_vllm=False,
                          remove_unused_columns=False)
        trainer=ProductTrainer(model=model,args=args,processing_class=tok,reward_funcs=reward,
                               train_dataset=Dataset.from_list(list(items.values())),callbacks=[History()])
        status("training "+arm, update=0, trainable_parameters=count)
        start=monotonic()
        trainer.train()
        state["train_seconds"][arm]=monotonic()-start
        records=[json.loads(line) for line in group_log.read_text().splitlines()]
        assert trainer.state.global_step==STEPS and [r["expression"] for r in records]==[q for batch in schedule for q in batch]
        assert sum(r["marked"] for r in records)>0
        return records[:8]

    def evaluate(split,arm):
        dst = root/"evaluations"/split/rid/arm/"predictions.csv"
        status("evaluating "+split+" "+arm)
        predict(SimpleNamespace(dtype="auto",kit=kit,adapter=root/"checkpoints"/rid/arm/f"step-{STEPS:04d}",
                                split=split,prompt="standard_equations",output=dst,max_new_tokens=128),render_prompt=messages)
        metrics=audit_predictions(kit,split,dst)
        write_json(dst.with_name("metrics.json"),metrics)
        state["metrics"].setdefault(split,{})[arm]=metrics
        status("scored "+split+" "+arm, last_correct=metrics["all"]["correct"],
               last_hard=metrics["templates"][TEMPLATES[-1]]["correct"])
        return metrics["all"]["correct"],metrics["templates"][TEMPLATES[-1]]["correct"]

    try:
        status("verified inputs")
        baseline.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,
                                         allow_patterns=["*.safetensors","*.json","merges.txt"])
        initial={}
        scores={}
        for arm in ("control","weighted"):
            initial[arm]=fit(arm)
            gc.collect()
            torch.cuda.empty_cache()
            scores[arm]=evaluate("holdout",arm)
            gc.collect()
            torch.cuda.empty_cache()
        if initial["control"] != initial["weighted"]:
            raise RuntimeError("The first matched rollout minibatch checks disagree")
        parent_metrics=parent["metrics"]["holdout"][SOURCE]
        baseline_score=(parent_metrics["all"]["correct"],parent_metrics["templates"][TEMPLATES[-1]]["correct"])
        def better(left,right):
            return all(x>y for x,y in zip(left,right,strict=True))
        selected=None
        if better(scores["weighted"],scores["control"]) and better(scores["weighted"],baseline_score):
            selected="weighted"
        elif better(scores["control"],baseline_score):
            selected="control"
        state["selected"]=selected
        if selected:
            evaluate("validation",selected)
        status("complete")
    except Exception as exc:
        status("failed",error=repr(exc))
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
