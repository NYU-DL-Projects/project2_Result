"""Rebuild the T40 -> T47 lineage under the Level-2 rule: final answer and surface structure only.

T39 kept a T36 rollout only after Python recomputed each written equation, Q11 kept a partial-product draw only
under the same check, and T45 trained on traces selected that way. T47's own filter had no such check, yet T47
copied 480 traces chosen with it and sampled the rest from T40 and T45. This module removes the check from
the whole chain and changes nothing else.

- T60 (clean T40): T39's uniform selection over the same T36 provided-label rollouts with the arithmetic check
  switched off (`trace_sft_examples(..., arithmetic=False)`). Each `DD * DD - DD` trace is then replaced by a
  Q11 partial-product trace. Q11's archived draws are re-filtered by final answer and shape, and a hard
  question Q11 never sampled is collected here with the same T36 adapter, prompts and phase schedule. A hard
  question still without one leaves the SFT set: run 12-05-22-58 drew 832 times for `train_0565` and none passed.
- T61 (clean T47): T47's corpus builder over T60's SFT examples, rollouts and holdout predictions, plus the
  T35 holdout predictions T47 also read. Outputs of T39, T40, T43 and T45 are excluded. T45's rollouts filled
  20 of T47's hard traces; T61 instead samples T60's selected adapter with the training prompt on every
  question still uncovered (`TOP_UP_DRAWS` each) and keeps one accepted draw.

Collection prompts are Q11's texts, rebuilt here by string slicing: the expression, its operands and their surface
tens and ones, never a computed value. This module contains no multiplication, subtraction, floor division or
modulo, which a unit test checks, and imports nothing that does.
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from clean_trace_filter import (HARD, T35_BIN_RUN, T35_REF_RUN, build_full_corpus, format_only_partial_products,
                                format_only_working, trace_rank)

T36_RUN = "12-04-07-52_D_grpo-reward-sampling-T36-fromT21-provided-label"
T36_SHA256 = "3357f4f78e74423d96cce71311c2d887cddb2c5b42e87f828666c0aec1fc1266"  # Step 325, Q11's sampler.

Q11_RUN = "12-04-12-30_C_sft-grpo-Q11-fromT39-partials"
Q11_PHASES = ("", "remaining", "units-first")  # Q11 wrote each later phase into a subfolder of the first.
# Q11's rounds in order: (prompt mode, seed). Later rounds run only for questions still uncovered.
def _alternate(first, second, rounds, seed):
    return tuple((mode, seed + i) for i, mode in enumerate(m for _ in range(rounds) for m in (first, second)))


SCHEDULE = ((("generic", 4200),) + tuple(("operand-hint", 4201 + i) for i in range(3))
            + _alternate("left-skeleton", "right-skeleton", 8, 4300) + _alternate("left-units", "right-units", 16, 4400))
DRAWS, QUESTIONS_PER_CALL, TEMPERATURE = 16, 4, 0.9
PARTIALS_FILE = "partials.json"
# T60's change for T130's root: T36's rollouts, then a fresh collection for every hard question, Q11 unread.
FRESH_PARTIALS = "fresh-partials"
# T47 also read T45's rollouts. T61 replaces them with draws from T60's selected adapter under the training
# prompt and rollout settings (temperature 1.0, 128 tokens) on each question its sources leave uncovered.
TOP_UP_DRAWS = 64


def instruction(expression, mode):
    """Q11's collection prompt for one `DD * DD - DD` question; tens and ones are cut from the operand strings."""
    a, b, c = HARD.fullmatch(expression).groups()
    if mode == "generic":
        return (f"Solve {expression}. Split the second factor into tens and ones. Show the two partial products, "
                "then their sum, then the subtraction, as four separate numeric equations. End with FINAL: <integer>.")
    if mode in ("left-units", "right-units"):
        x, y = (b, a) if mode == "left-units" else (a, b)
        return (f"{expression}\nWrite the ones product first, then the tens product. Add the results carefully, "
                f"carrying into the thousands when needed. Subtract {c}. Write only these five lines, filling each blank:\n"
                f"{x} * {y[1]} = ___\n{x} * {y[0]}0 = ___\n___ + ___ = ___\n___ - {c} = ___\nFINAL: ___")
    if mode in ("left-skeleton", "right-skeleton"):
        x, y = (b, a) if mode == "left-skeleton" else (a, b)
        return (f"Calculate {expression} by partial products. Copy both left sides exactly and replace the blanks "
                f"with numbers. Use just these five lines:\n{x} * {y[0]}0 = ___\n{x} * {y[1]} = ___\n"
                f"___ + ___ = ___\n___ - {c} = ___\nFINAL: ___")
    if mode != "operand-hint":
        raise ValueError(f"Unknown Q11 prompt mode {mode!r}")
    return (f"Solve {expression}. Write exactly five lines. First write {a} * {b[0]}0 = its result. "
            f"Second write {a} * {b[1]} = its result. Third add those two results. Fourth subtract {c} "
            "from the sum. On the last line write FINAL: followed by the integer. Use numbers and equations only.")


def t36_groups(result_root):
    return result_root / "logs" / T36_RUN / "grpo/groups.jsonl"


def teacher(result_root):
    """T36 provided-label step 325, the adapter that sampled T39's rollouts and every Q11 draw."""
    for folder in ("grpo/step-0325", "adapter"):
        path = result_root / "checkpoints" / T36_RUN / folder
        weights = path / "adapter_model.safetensors"
        if ((path / "adapter_config.json").is_file() and weights.is_file()
                and sha256(weights.read_bytes()).hexdigest() == T36_SHA256):
            return path
    raise FileNotFoundError(f"Place T36 step-0325 (SHA-256 {T36_SHA256}) under {result_root / 'checkpoints' / T36_RUN}")


def replay_partials(result_root, rows, q11=True):
    """Q11's first accepted partial product per question, re-filtered by final answer and shape only.

    Q11 first scanned T36's rollouts, then its three collection phases in order. A draw counts only if it
    finished within 128 tokens, as in Q11. With `q11=False` (T60 `fresh-partials`, T130's root) only T36's
    rollouts are scanned and Q11's archive is not read: Q11 chose which questions to sample again by a Python
    check of the written equations, so T130 collects every remaining question anew with `collect`.
    """
    keep, draws = {}, 0
    with t36_groups(result_root).open() as stream:
        for line in stream:
            group = json.loads(line)
            if group["train_id"] in rows:
                for draw in group["draws"]:
                    if format_only_partial_products(rows[group["train_id"]], draw["completion"]):
                        keep.setdefault(group["train_id"], draw["completion"])
    folder = result_root / "evaluations/train" / Q11_RUN
    for phase in Q11_PHASES if q11 else ():
        with (folder / phase / "candidates.jsonl").open() as stream:
            for line in stream:
                draw = json.loads(line)
                draws += 1
                if (draw["id"] in rows and draw["finished"]
                        and format_only_partial_products(rows[draw["id"]], draw["completion"])):
                    keep.setdefault(draw["id"], draw["completion"])
    return keep, draws


def hard_rows(train_rows, examples):
    by_id = {row["id"]: row for row in train_rows}
    return {e["id"]: by_id[e["id"]] for e in examples if HARD.fullmatch(e["expression"])}


def t60_corpus(train_rows, examples, partials):
    """Replace every `DD * DD - DD` trace with its partial product; a hard question without one is left out."""
    hard = hard_rows(train_rows, examples)
    corpus = []
    for example in examples:
        if example["id"] in hard and example["id"] not in partials:
            continue
        text = partials[example["id"]] if example["id"] in hard else example["completion"]
        if example["id"] in hard and not format_only_partial_products(hard[example["id"]], text):
            raise ValueError(f"Partial product for {example['id']} fails the Level-2 filter")
        corpus.append({"id": example["id"], "expression": example["expression"], "completion": text})
    return corpus


def t61_sources(result_root, t60_run):
    """T47's source priorities with T40 replaced by T60 and every Level-3-lineage run dropped."""
    rollouts = ((f"{t60_run}/grpo", result_root / "logs" / t60_run / "grpo/groups.jsonl"),)
    return t60_run, rollouts, (t60_run, T35_REF_RUN, T35_BIN_RUN)


def t61_corpus(result_root, train_rows, t60_run, seed=42):
    # build_full_corpus skips absent sources; here every source must exist so none is silently replaced by top-up.
    sft_run, rollouts, holdouts = t61_sources(result_root, t60_run)
    files = [result_root / "configs" / sft_run / "sft-examples.jsonl", *(path for _, path in rollouts)]
    folders = [result_root / "evaluations/holdout" / run / "grpo" for run in holdouts]
    missing = [str(path) for path in files if not path.is_file()]
    missing += [f"{path}/step-*/predictions.jsonl" for path in folders if not list(path.glob("step-*/predictions.jsonl"))]
    if missing:
        raise FileNotFoundError(f"T61 needs these inputs on Drive: {missing}")
    corpus = build_full_corpus(result_root, train_rows, *t61_sources(result_root, t60_run), seed=seed)
    allowed = (t60_run, T35_REF_RUN, T35_BIN_RUN)
    if any(not item["source_run"].startswith(allowed) for item in corpus):
        raise ValueError("T61 may only copy traces from T60 and the T35 holdout predictions")
    return corpus


def uncovered(train_rows, corpus):
    covered = {item["id"] for item in corpus}
    return sorted(row["id"] for row in train_rows if row["id"] not in covered)


def top_up(train_rows, corpus, completions_path, label, seed=42):
    """Add one finished, final-answer-plus-format-accepted draw per uncovered question, in T47's order."""
    by_id = {row["id"]: row for row in train_rows}
    missing = set(uncovered(train_rows, corpus))
    best = {}
    with completions_path.open() as stream:
        for line in stream:
            draw = json.loads(line)
            key, text = draw["id"], draw["completion"]
            if key not in missing:
                raise ValueError(f"Top-up draw for a covered or unknown question: {key}")
            if draw["finished"] and format_only_working(by_id[key], text):
                if key not in best or trace_rank(seed, "t47-clean-trace", text) < trace_rank(seed, "t47-clean-trace", best[key]):
                    best[key] = text
    added = [{"id": key, "expression": by_id[key]["expression"], "completion": text, "source_run": label}
             for key, text in best.items()]
    return sorted([*corpus, *added], key=lambda item: trace_rank(seed, "t47-clean-order", item["id"]))


def read_train(kit):
    with (kit / "train.csv").open(newline="") as stream:
        return {row["id"]: row for row in csv.DictReader(stream)}


def collect(kit, adapter, ids_path, output):
    """Collect partial products for the listed hard questions with T36 under Q11's prompts and schedule."""
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed
    from group_model import completion_length, load_model

    digest = sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if digest != T36_SHA256:
        raise ValueError(f"Unexpected T36 adapter checksum {digest}")
    by_id = read_train(kit)
    ids = json.loads(ids_path.read_text())
    if not ids or not all(key in by_id and HARD.fullmatch(by_id[key]["expression"]) for key in ids):
        raise ValueError("Collect only listed DD * DD - DD training questions")
    output.mkdir(parents=True, exist_ok=True)
    base, tok = load_model("auto")  # bf16 where supported (Q11 ran on an L4 in bf16), otherwise fp16.
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    config = GenerationConfig(max_new_tokens=128, do_sample=True, temperature=TEMPERATURE, top_p=1.0, top_k=None,
                              pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                              bos_token_id=tok.bos_token_id)
    keep, rounds = {}, []
    with (output / "candidates.jsonl").open("x") as stream:
        for number, (mode, seed) in enumerate(SCHEDULE, 1):
            pending = [key for key in ids if key not in keep]
            if not pending:
                break
            set_seed(seed)
            for start in range(0, len(pending), QUESTIONS_PER_CALL):
                batch = [key for key in pending[start:start + QUESTIONS_PER_CALL] for _ in range(DRAWS)]
                prompts = [tok.apply_chat_template([{"role": "user", "content": instruction(by_id[key]["expression"], mode)}],
                                                   tokenize=False, add_generation_prompt=True) for key in batch]
                inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    generated = model.generate(**inputs, generation_config=config)[:, inputs["input_ids"].shape[1]:]
                for key, tokens, text in zip(batch, generated.tolist(),
                                             tok.batch_decode(generated, skip_special_tokens=True), strict=True):
                    length, finished = completion_length(tokens, {tok.eos_token_id})
                    kept = finished and format_only_partial_products(by_id[key], text)
                    if kept:
                        keep.setdefault(key, text)
                    stream.write(json.dumps({"id": key, "round": number, "mode": mode, "completion": text,
                                             "tokens": length, "finished": finished, "accepted": kept}) + "\n")
                stream.flush()
            rounds.append({"round": number, "mode": mode, "seed": seed, "questions": len(pending),
                           "covered": len(keep)})
            print(json.dumps(rounds[-1]), flush=True)
    (output / PARTIALS_FILE).write_text(json.dumps(keep, indent=2) + "\n")
    report = {"teacher": T36_RUN, "teacher_sha256": digest, "required": len(ids), "covered": len(keep),
              "missing": sorted(set(ids).difference(keep)), "rounds": rounds, "gate_passed": len(keep) == len(ids)}
    (output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect"])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.kit, args.adapter, args.ids, args.output)


if __name__ == "__main__":
    main()
