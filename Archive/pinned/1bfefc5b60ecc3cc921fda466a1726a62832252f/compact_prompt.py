"""Q16. Select fixed verbal prompts on eligible training expressions, then confirm on holdout."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes
from group_recipes import TEMPLATES, allocate_run, prompt_for, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer

PARENT = "12-04-23-31_C_sft-grpo-T48-fromT35-chain"
SOURCE_HASH = "78db1fc5b09926734375dcf9d23244ee92209da14414620843360730fede8723"
PLAIN = ("Answer arithmetic questions using only short equations in plain text, one per line. "
         "Omit prose, headings, numbering and LaTeX. Put FINAL: followed by your integer answer alone on the last line.")
PROMPTS = {
    "original": (None, prompt_for("{expression}", "split_multiplication")[0]["content"]),
    "terse": (PLAIN, "Calculate {expression}. Use standard order of operations. For two-digit multiplication, expand one factor into its tens and ones and write each partial product before adding them."),
    "round": (PLAIN, "Calculate {expression}. When multiplying two two-digit numbers, round one factor to a nearby ten, multiply, and correct for the difference. Finish the original calculation."),
    "columns": (PLAIN, "Calculate {expression}. For two-digit multiplication, use long multiplication: multiply by the ones digit first, then by the tens digit at its place value, then add. Finish the original calculation."),
    "chinese": ("只写简短的等式，每行一步。不要解释，不要用标题或 LaTeX。最后单独一行写 FINAL: 和整数答案。",
                "计算 {expression}。按运算顺序计算。两位数乘法用竖式思路，先算个位的部分积，再算十位的部分积，合并后完成原式。"),
}


def messages(expression, name):
    system, user = PROMPTS[name]
    head = [{"role": "system", "content": system}] if system else []
    return head + [{"role": "user", "content": user.format(expression=expression)}]


def panel(rows):
    eligible = set(training_pool(rows, "split_multiplication"))
    buckets = defaultdict(list)
    for row in rows:
        if row["id"] in eligible:
            buckets[template_of(row["expression"])].append(row)
    rng = Random(SEED + 16)
    selected = []
    for template in TEMPLATES:
        n = 90 if template == TEMPLATES[-1] else 18
        selected.extend(rng.sample(sorted(buckets[template], key=lambda r: r["id"]), n))
    rng.shuffle(selected)
    return selected


def audit_panel(rows, path):
    preds = read_rows(path)
    traces = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
    by_template = Counter()
    invalid = capped = 0
    for row, pred, trace in zip(rows, preds, traces, strict=True):
        assert row["id"] == pred["id"] == trace["id"]
        value = parse_answer(trace["completion"])
        assert value == int(pred["answer"]) == trace["prediction"] and 0 <= trace["tokens"] <= 128
        by_template[template_of(row["expression"])] += int(value == int(row["answer"]) and value != INVALID)
        invalid += value == INVALID
        capped += not trace["finished"]
    # Each of five other templates contributes eighteen questions, versus ninety multiply-subtract.
    weighted = 5 * sum(by_template[t] for t in TEMPLATES[:-1]) + by_template[TEMPLATES[-1]]
    return dict(correct_by_template=dict(by_template), correct=sum(by_template.values()),
                weighted_correct=weighted, weighted_denominator=540, invalid=invalid, capped=capped)


def run(kit):
    import torch
    import baseline
    from huggingface_hub import snapshot_download
    from group_model import predict

    if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("Q16 requires one L4")
    root = drive_results()
    if list((root / "configs").glob("*_F_prompt-generation-Q16-fromT48-compact/run.json")):
        raise FileExistsError("A Q16 run already exists")
    source = root / "checkpoints" / PARENT / "structure/step-0150"
    hashes = adapter_hashes(source)
    if hashes["adapter_model.safetensors"] != SOURCE_HASH:
        raise ValueError("Unexpected source adapter")
    cfg = allocate_run(root / "configs", "F_prompt-generation", "Q16", "T48", notebook_feature="compact")
    sample = panel(read_rows(kit / "train.csv"))
    state = dict(run_id=cfg.name, task="Q16", source_run=PARENT, checkpoint="structure/step-0150",
                 gpu=torch.cuda.get_device_name(), source_hashes=hashes, prompts=PROMPTS,
                 train_ids=[r["id"] for r in sample], panel_seed=SEED+16, scores={},
                 max_new_tokens=128, holdout_minimum={"overall":283,"multiply_subtract":33})
    def status(stage):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(cfg / "run.json", state)
        print(cfg.name, stage, flush=True)

    def score(split, rows, name):
        status(f"evaluating {split} {name}")
        dest = root / "evaluations" / split / cfg.name / name / "predictions.csv"
        predict(SimpleNamespace(dtype="auto", kit=kit, adapter=source, split=split, prompt=name,
                                output=dest, max_new_tokens=128), rows=rows, render_prompt=messages)
        gc.collect()
        torch.cuda.empty_cache()
        metrics = audit_panel(rows, dest) if split == "train" else audit_predictions(kit, split, dest)
        write_json(dest.with_name("metrics.json"), metrics)
        return metrics

    try:
        status("loading T48")
        baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                                          allow_patterns=["*.safetensors","*.json","merges.txt"])
        for name in PROMPTS:
            state["scores"][name] = score("train", sample, name)
        def key(name):
            m = state["scores"][name]
            return m["weighted_correct"], m["correct_by_template"][TEMPLATES[-1]]
        winner = max(list(PROMPTS)[1:], key=key)
        state["best_alternative"] = winner
        if key(winner) > key("original"):
            state["holdout"] = score("holdout", split_rows(kit, "holdout"), winner)
            hold = state["holdout"]
            if hold["all"]["correct"] >= 283 and hold["templates"][TEMPLATES[-1]]["correct"] >= 33:
                state["validation"] = score("validation", split_rows(kit, "validation"), winner)
        status("complete")
    except Exception as exc:
        state["error"]=repr(exc)
        status("failed")
        raise


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("kit", type=Path)
    run(cli.parse_args().kit)
