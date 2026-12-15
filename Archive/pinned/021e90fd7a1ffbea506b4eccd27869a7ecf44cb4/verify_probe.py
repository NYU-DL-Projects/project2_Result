"""Q30: would a self-check catch the model's own multiply-subtract errors? Measurement only; nothing is trained.

H.W. proposed letting the model check its own result. Before building check-and-redo traces, Q30 measures whether a
check written by the model separates its right answers from its wrong ones. For every `DD * DD - DD` training question
the source adapter answers greedily (repetition penalty 1.0, as in fill-in collection). Before its `FINAL` line the
check head `R + c = ` is inserted, with R copied from the model's final answer and c the question's subtrahend, and the
model writes one number V. The check agrees when V repeats, as text, the minuend S the model itself wrote: the left
side of its first subtraction from a number of three or more digits (`4503 - 22 = 4481` in T61's traces,
`4503 - 100 = 4403` in T116's). Reported per right and wrong answer: agree, disagree, no check value.

Level 2: the inserted text is a copy of the model's own answer and the question's operand; agreement is a text
comparison of two numbers the model wrote. Labels are read only to split right from wrong answers in the report.
"""

import argparse
import json
from pathlib import Path
import re
import sys

from clean_trace_filter import HARD, _normalize_lines
from fill_in import _generate, blank
from group_recipes import prompt_for
from group_workflow import read_rows, write_json

MINUEND = re.compile(r"([0-9]{3,}) - [0-9]+ = ")
FINAL = re.compile(r"FINAL: (-?[0-9]+)")


def check_prefix(expression, draft):
    """(prefix ending in the check head, the model's minuend S, its answer R), or None if the draft lacks either."""
    lines = _normalize_lines(draft)
    if not lines or not FINAL.fullmatch(lines[-1]):
        return None
    answer = FINAL.fullmatch(lines[-1])[1]
    minuend = next((m[1] for m in map(MINUEND.match, lines[:-1]) if m), None)
    if minuend is None:
        return None
    c = HARD.fullmatch(expression)[3]
    return "\n".join(lines[:-1]) + f"\n{answer} + {c} = ", minuend, answer


def probe(model, tok, rows):
    """One greedy draft and one greedy check value per row. Returns per-row records."""
    chats = [tok.apply_chat_template(prompt_for(row["expression"], "one_step_per_line"), tokenize=False,
                                     add_generation_prompt=True) for row in rows]
    drafts = _generate(model, tok, chats, 0.0, 128)
    records, pending = [], []
    for index, (row, (draft, finished)) in enumerate(zip(rows, drafts, strict=True)):
        built = check_prefix(row["expression"], draft) if finished else None
        last = (_normalize_lines(draft) or [""])[-1]
        records.append({"id": row["id"], "expression": row["expression"], "draft": draft, "check": None,
                        "answer": FINAL.fullmatch(last)[1] if finished and FINAL.fullmatch(last) else None})
        if built:
            records[-1].update(prefix=built[0], minuend=built[1], answer=built[2])
            pending.append(index)
    replies = _generate(model, tok, [chats[i] + records[i]["prefix"] for i in pending], 0.0, 8)
    for index, (text, _) in zip(pending, replies, strict=True):
        records[index]["check"] = blank(text, strict=True)
    return records


def summarize(records, labels):
    counts = {f"{truth} answer, {outcome}": 0 for truth in ("right", "wrong")
              for outcome in ("check agrees", "check disagrees", "no check")}
    for record in records:
        truth = "right" if record.get("answer") == labels[record["id"]] else "wrong"
        if record.get("check") is None:
            outcome = "no check"
        else:
            outcome = "check agrees" if record["check"] == record["minuend"] else "check disagrees"
        record["outcome"] = f"{truth} answer, {outcome}"
        counts[record["outcome"]] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["probe"])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    from peft import PeftModel
    from group_model import load_model

    rows = [row for row in read_rows(args.kit / "train.csv") if HARD.fullmatch(row["expression"])]
    labels = {row["id"]: str(int(row["answer"])) for row in rows}
    base, tok = load_model("auto")
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    model.requires_grad_(False)
    records = probe(model, tok, rows)
    counts = summarize(records, labels)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "checks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    write_json(args.output / "verify-probe.json", {"questions": len(rows), **counts})
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    sys.exit(main())
