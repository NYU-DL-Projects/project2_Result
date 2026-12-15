"""Collect verbatim multiplication demonstrations on the exact 67 T39 training questions."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

UNIFORM = "12-04-10-15_C_sft-grpo-T38-fromT36-uniform"
TARGETED = "12-04-11-14_C_sft-grpo-T38-fromT36-targeted"
TEACHER = "12-04-07-52_D_grpo-reward-sampling-T36-fromT21-provided-label"
TEACHER_HASH = "3357f4f78e74423d96cce71311c2d887cddb2c5b42e87f828666c0aec1fc1266"
HARD = re.compile(r"(\d{2}) \* (\d{2}) - (\d{2})")
EQUATION = re.compile(r"(\d+)\s*([*+-])\s*(\d+)\s*=\s*(-?\d+)")


def verified(row, text):
    """Accept connected, fully checked equations. Never compose a supervised target."""
    a, b, c = map(int, HARD.fullmatch(row["expression"]).groups())
    lines = [line.strip() for line in text.translate(str.maketrans("×−", "*-")).strip().splitlines() if line.strip()]
    if len(lines) != 5 or not re.fullmatch(r"FINAL:\s*" + str(row["answer"]), lines[-1]):
        return False
    equations = [EQUATION.fullmatch(line) for line in lines[:-1]]
    if not all(equations):
        return False
    parts = []
    for equation in equations:
        left, op, right, answer = equation.groups()
        x, y, value = int(left), int(right), int(answer)
        if {"*": x*y, "+": x+y, "-": x-y}[op] != value:
            return False
        parts.append((x, op, y, value))
    if [p[1] for p in parts] != ["*", "*", "+", "-"]:
        return False
    terms = sorted(sorted((x, y)) for x, _, y, _ in parts[:2])
    splits = [sorted([sorted((x, y//10*10)), sorted((x, y%10))]) for x, y in [(a,b), (b,a)]]
    x, _, y, product = parts[2]
    return (terms in splits and sorted((x, y)) == sorted(p[-1] for p in parts[:2])
            and parts[3] == (product, "-", c, int(row["answer"])))


def question_set(root, kit):
    from group_recipes import holdout_ids
    with (kit / "train.csv").open() as stream:
        data = list(csv.DictReader(stream))
    train = {r["id"]: r for r in data}
    examples = [json.loads(line) for line in (root/"configs"/UNIFORM/"sft-examples.jsonl").read_text().splitlines()]
    ids = [e["id"] for e in examples if HARD.fullmatch(e["expression"])]
    assert len(examples) == len({e["id"] for e in examples}) == 480 and len(ids) == 67
    assert all(train[e["id"]]["expression"] == e["expression"] for e in examples)
    assert not (set(holdout_ids(data)) & {e["id"] for e in examples})
    return {i:train[i] for i in ids}


def scan(root, kit):
    rows = question_set(root, kit)
    keep, counts = {}, {}
    with (root/"logs"/TEACHER/"grpo/groups.jsonl").open() as stream:
        total = 0
        for line in stream:
            group = json.loads(line)
            key = group["train_id"]
            if key not in rows:
                continue
            for draw in group["draws"]:
                total += 1
                if verified(rows[key], draw["completion"]):
                    keep.setdefault(key, draw["completion"])
    counts.update(original_candidates=total, original_covered=len(keep))
    return rows, keep, counts


def instruction(expr, mode):
    a,b,c = map(int,HARD.fullmatch(expr).groups())
    if mode == "generic":
        return (f"Solve {expr}. Split the second factor into tens and ones. Show the two partial products, "
                "then their sum, then the subtraction, as four separate numeric equations. End with FINAL: <integer>.")
    if mode in ("left-units", "right-units"):
        x,y=(b,a) if mode=="left-units" else (a,b)
        return (f"{expr}\nWrite the ones product first, then the tens product. Add the results carefully, "
                f"carrying into the thousands when needed. Subtract {c}. Write only these five lines, filling each blank:\n"
                f"{x} * {y%10} = ___\n{x} * {y//10*10} = ___\n___ + ___ = ___\n___ - {c} = ___\nFINAL: ___")
    if mode in ("left-skeleton", "right-skeleton"):
        x, y = (b,a) if mode == "left-skeleton" else (a,b)
        return (f"Calculate {expr} by partial products. Copy both left sides exactly and replace the blanks "
                f"with numbers. Use just these five lines:\n{x} * {y//10*10} = ___\n{x} * {y%10} = ___\n"
                f"___ + ___ = ___\n___ - {c} = ___\nFINAL: ___")
    return (f"Solve {expr}. Write exactly five lines. First write {a} * {b//10*10} = its result. "
            f"Second write {a} * {b%10} = its result. Third add those two results. Fourth subtract {c} "
            "from the sum. On the last line write FINAL: followed by the integer. Use numbers and equations only.")


def collect(root, kit, output, previous=None):
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed
    from group_model import load_model, completion_length
    from group_workflow import write_json
    rows, keep, counts = scan(root, kit)
    modes = ["generic", "operand-hint", "operand-hint", "operand-hint"]
    first_seed = 4200
    if previous is not None:
        previous_report = json.loads((previous/"coverage.json").read_text())
        earlier = json.loads((previous/"verified.json").read_text())
        if (len(earlier) != previous_report["covered"] or not set(earlier) <= rows.keys()
                or not all(verified(rows[i], text) for i, text in earlier.items())):
            raise ValueError("The preceding verified coverage set is inconsistent")
        keep.update(earlier)
        counts["previous_coverage"] = len(earlier)
        modes = ["left-skeleton", "right-skeleton"] * 8
        first_seed = 4300
        if previous_report.get("previous_coverage") is not None:
            modes = ["left-units", "right-units"] * 16
            first_seed = 4400
    output.mkdir(parents=True,exist_ok=True)
    if (output/"coverage.json").is_file():
        return json.loads((output/"coverage.json").read_text())
    target = output/"candidates.jsonl"
    assert not target.exists(), "Candidate collection already started in this folder"
    chk = root/"checkpoints"/TEACHER/"grpo"/"step-0325"
    digest=sha256((chk/"adapter_model.safetensors").read_bytes()).hexdigest()
    assert digest == TEACHER_HASH
    base, tok=load_model("bf16")
    model=PeftModel.from_pretrained(base,str(chk)).eval()
    gc=GenerationConfig(max_new_tokens=128,do_sample=True,temperature=0.9,top_p=1.0,top_k=None,
                        pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,bos_token_id=tok.bos_token_id)
    rounds=[]
    with target.open("x") as stream:
        for index,mode in enumerate(modes):
            pending=[i for i in rows if i not in keep]
            if not pending:
                break
            set_seed(first_seed+index)
            for start in range(0,len(pending),4):
                batch=[i for i in pending[start:start+4] for _ in range(16)]
                prompts=[tok.apply_chat_template([{"role":"user","content":instruction(rows[i]["expression"],mode)}],
                             tokenize=False,add_generation_prompt=True) for i in batch]
                inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    ids=model.generate(**inputs,generation_config=gc)[:,inputs["input_ids"].shape[1]:]
                for i, tokens, text in zip(batch,ids.tolist(),tok.batch_decode(ids,skip_special_tokens=True),strict=True):
                    length,finished=completion_length(tokens,{tok.eos_token_id})
                    good=finished and verified(rows[i],text)
                    if good:
                        keep.setdefault(i,text)
                    stream.write(json.dumps(dict(id=i,completion=text,finished=finished,tokens=length,
                                                 verified=good,round=index+1))+"\n")
                stream.flush()
            rounds.append(dict(round=index+1,mode=mode,seed=first_seed+index,draws=16*len(pending),covered=len(keep)))
            write_json(output/"progress.json",rounds)
            print(rounds[-1],flush=True)
    write_json(output/"verified.json",keep)
    report=dict(**counts,teacher=TEACHER,teacher_sha256=digest,required=len(rows),covered=len(keep),
                missing=sorted(set(rows)-set(keep)),rounds=rounds,training_gate_passed=len(keep)==len(rows))
    write_json(output/"coverage.json",report)
    return report


def mixed_schedule(rows, groups_path, seed):
    """Two mixed-success questions and six other questions per update, without repeats within an update."""
    import random
    from itertools import cycle
    train = {r["id"]:r for r in rows}
    groups = [json.loads(line) for line in groups_path.read_text().splitlines()]
    if len(groups) != 2992 or not {g["train_id"] for g in groups} <= train.keys():
        raise ValueError("Expected the 2,992 original T39 training groups outside the holdout")
    mixed = {g["train_id"] for g in groups if HARD.fullmatch(train[g["train_id"]]["expression"])
             and 0 < g["correct"] < 8}
    if len(mixed) < 2:
        raise ValueError("Insufficient mixed-success multiply–subtract questions")
    rng = random.Random(seed)
    def focused_ids():
        while True:
            pool = sorted(mixed)
            rng.shuffle(pool)
            yield from pool
    focus = focused_ids()
    other = cycle(g["train_id"] for g in groups if g["train_id"] not in mixed)
    schedule = []
    for _ in range(374):
        batch = []
        for stream, size in ((focus, 2), (other, 8)):
            while len(batch) < size:
                key = next(stream)
                if key not in batch:
                    batch.append(key)
        schedule.append(batch)
    return sorted(mixed), schedule
