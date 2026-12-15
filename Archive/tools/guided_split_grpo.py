"""T81. Compare ending-zero GRPO with and without an exact-final linked-split premium."""
from datetime import datetime, timezone
from functools import partial
import gc
import json
from pathlib import Path
from types import SimpleNamespace

from ending_zero_policy import guided_trainer
from group_recipes import allocate_run, template_of
from group_workflow import drive_results, read_rows, split_rows, write_json
from layout_sampling import read_records
from partial_pilot import evaluate_records
from place_value import linked_styles
from q21_grpo import REFERENCES, TRAIN_SEED, STEPS
from reward import parse_answer
from soft_gate_pilot import BASE_REVISION, HARD, adapter_hashes, hierarchy, train, messages as parent_messages
from split_trial import ARM, PARENT, SOURCE, WEIGHT
from suffix_sampling import experiment_prompt, holdout_scores

T80 = "12-07-00-14_D_grpo-reward-sampling-T80-fromT67-q21-hierarchy"
FEATURE = "guided-split"
BONUS = 1.4
ARMS = ("guided-control", "guided-premium")


def split_reward(expression, completion, gold, correct_work_reward):
    if parse_answer(completion) == gold and linked_styles(expression, completion, exact_place=True):
        return BONUS
    return hierarchy(expression, completion, gold, correct_work_reward)


def run(kit, change=""):
    import baseline
    import group_model
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("T81 requires one NVIDIA L4")
    root = drive_results()
    cfg = root / "configs"
    control = json.loads((cfg / T80 / "run.json").read_bytes())
    panel = json.loads((cfg / T80 / "questions.json").read_bytes())
    source = root / "checkpoints" / PARENT / SOURCE
    hashes = adapter_hashes(source)
    prior = json.loads((cfg / PARENT / "run.json").read_bytes())
    prompt = experiment_prompt("{expression}", "q21-check")[0]["content"]
    if (control["stage"] != "complete" or control["prompts"]["q21-check"] != prompt
            or control["parent"] != PARENT or control["source"] != SOURCE or control["base_revision"] != BASE_REVISION
            or hashes != control["source_hashes"] or hashes != prior["fit"][ARM]["hashes"] or hashes["adapter_model.safetensors"] != WEIGHT):
        raise ValueError("Parent, prompt or reference differs from T80")
    by_id = {r["id"]: r for r in read_rows(kit / "train.csv")}
    rows = [by_id[i] for i in panel["train"]]
    hold = split_rows(kit, "holdout")
    hard = [r for r in hold if template_of(r["expression"]) == HARD]
    train_expr = {r["expression"] for r in rows}
    if (len(rows) != 120 or len(train_expr) != 120 or any(template_of(q) != HARD for q in train_expr)
            or len(hold) != 300 or len(hard) != 50 or [r["id"] for r in hold] != panel["holdout"]
            or train_expr & {r["expression"] for r in hold + split_rows(kit, "validation")}):
        raise ValueError("Mismatched question panel")
    model = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    baseline.MODEL = group_model.MODEL = model
    tok = AutoTokenizer.from_pretrained(model)
    messages = partial(experiment_prompt, change="q21-check")
    longest = max(len(tok.apply_chat_template(messages(r["expression"]), tokenize=True, add_generation_prompt=True)) for r in rows)
    if longest != control["max_train_prompt_tokens"]["q21-check"] or longest > 512:
        raise ValueError("Unexpected training prompt lengths")
    if change not in ("", "check-link"):
        raise ValueError("Unknown T81 variant")
    prior_control = None
    if change:
        primary, = cfg.glob("*_D_grpo-reward-sampling-T81-fromT67-guided-split/run.json")
        paired = json.loads(primary.read_bytes())
        if (paired["source_hashes"] != hashes or paired["prompt"] != prompt
                or paired["fit"]["guided-control"]["updates"] != STEPS or not paired["metrics"]["guided-control"]
                or json.loads((primary.parent / "questions.json").read_bytes()) != panel):
            raise ValueError("Paired guided control is incomplete or incompatible")
        prior_control = paired["run_id"]
    suffix = "-" + change if change else ""
    if any(cfg.glob("*_D_grpo-reward-sampling-T81-fromT67-guided-split" + suffix + "/run.json")):
        raise FileExistsError("A T81 run already exists")
    dest = allocate_run(cfg, "D_grpo-reward-sampling", "T81", "T67", description=change, notebook_feature=FEATURE)
    rid = dest.name
    log = root / "logs" / rid
    log.mkdir(parents=True, exist_ok=False)
    write_json(dest / "questions.json", panel)
    s = dict(run_id=rid, parent=PARENT, source=SOURCE, source_hashes=hashes, parent_training_prompt=parent_messages("{expression}")[0]["content"],
             prompt=prompt, reference=T80, frozen_reference=REFERENCES["q21-check"], gpu=torch.cuda.get_device_name(),
             base_revision=BASE_REVISION, max_train_prompt_tokens=longest, max_prompt_length=512, max_new_tokens=128,
             train_seed=TRAIN_SEED, steps=STEPS, group_size=8, temperature=1, beta=0, learning_rate=1e-5,
             train_guidance="Q24 FirstProduct(force_zero=True), support-normalized likelihood on prefix",
             decoding="unconstrained single-pass greedy", worked_reward=1.1, linked_premium=BONUS,
             change=change, reused_control=prior_control, confirmed_split_sum_preserved=True, fit={}, metrics={}, target={})

    def report(stage, **fields):
        s.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(dest / "run.json", s)
        print(rid, stage, fields, flush=True)

    report("starting")
    try:
        for arm in (("guided-premium",) if change else ARMS):
            target = root / "checkpoints" / rid / arm / "step-0030"
            if adapter_hashes(source) != hashes:
                raise RuntimeError("T67 checkpoint changed")
            def progress(stage, **fields):
                report(arm + " " + stage, **fields)
            progress("training", groups_generated=0)
            s["fit"][arm] = train(source, target, rows, log / (arm + ".jsonl"), progress, 1.1,
                                  updates=STEPS, render_prompt=messages, train_seed=TRAIN_SEED, max_prompt_length=512,
                                  trainer_wrapper=guided_trainer, reward_fn=split_reward if arm == "guided-premium" else hierarchy)
            gc.collect()
            torch.cuda.empty_cache()
            report(arm + " greedy")
            path = root / "evaluations/holdout" / rid / arm / "predictions.csv"
            args = SimpleNamespace(kit=kit, adapter=target, split="holdout", prompt="q21-check",
                                   output=path, dtype="bf16", max_new_tokens=128)
            group_model.predict(args, rows=hold, render_prompt=experiment_prompt)
            records = read_records(path.with_suffix(".jsonl"))
            s["metrics"][arm] = holdout_scores(hold, records)
            hard_ids = {r["id"] for r in hard}
            s["target"][arm] = evaluate_records(hard, [r for r in records if r["id"] in hard_ids])
            gc.collect()
            torch.cuda.empty_cache()
            report(arm + " scored")
        if adapter_hashes(source) != hashes:
            raise RuntimeError("Frozen checkpoint changed")
        report("complete")
    except Exception as e:
        report("failed", error=repr(e))
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
