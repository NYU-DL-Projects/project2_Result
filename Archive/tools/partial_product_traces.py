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
T40_RUN = "12-04-12-42_C_sft-grpo-T40-fromT39-partials"
T43_RUN = "12-04-14-46_E_training-curriculum-T43-fromT40-carry-replay"
T45_CORPUS_FILENAME = "t45_verified_partials.jsonl"
T45_CORPUS_SHA256 = "be251ecaecd8aadeac1787bf3c0c83a32ddca37f1e24d94ede270f7c4eb00beb"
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


def working_non_hard(row, text):
    """Verify connected, arithmetically exact working lines for non-multiply-subtract templates."""
    from group_recipes import first_operation

    segments = text.strip().splitlines()
    final = int(row["answer"])
    expression = row["expression"]
    first = first_operation(expression)
    if first and " + " in expression and " * " in expression and len(segments) == 2:
        addend = expression.split(" + ")[0]
        chain = re.fullmatch(re.escape(expression + " = " + addend + " + ") + r"(\d+) = (-?\d+)", segments[0])
        if chain:
            value, answer = chain.groups()
            segments = [first + " = " + value, f"{addend} + {value} = {answer}", segments[-1]]
    if len(segments) != (3 if first else 2) or segments[-1].strip() != f"FINAL: {final}":
        return False
    if first and " + " in expression and " * " in expression:
        addend = expression.split(" + ")[0]
        prefix = expression + " = " + addend + " + "
        if segments[0].startswith(prefix) and segments[0][len(prefix):].isdigit():
            segments[0] = first + " = " + segments[0][len(prefix):]
    equations = []
    for line in segments[:-1]:
        match = re.fullmatch(r"\s*\(?\s*(-?\d+)\s*([*+-])\s*(-?\d+)\s*\)?\s*=\s*(-?\d+)\s*",
                             line.replace("×", "*").replace("−", "-"))
        if not match:
            return False
        left, op, right, result = match.groups()
        a, b = int(left), int(right)
        if {"*": a * b, "+": a + b, "-": a - b}[op] != int(result):
            return False
        equations.append((left, op, right, result))
    left, op, right, middle = equations[0]
    target = first or expression
    if f"{left} {op} {right}" != target and not (op in "+*" and f"{right} {op} {left}" == target):
        return False
    if not first:
        return int(middle) == final
    a, op2, b, end = equations[1]
    remaining = expression.replace("(" + first + ")", middle).replace(first, middle)
    if f"{a} {op2} {b}" != remaining and not (op2 in "+*" and f"{b} {op2} {a}" == remaining):
        return False
    return int(end) == final


def verified_working(row, text):
    """Require four-equation partial products on DD * DD - DD and checked connected working on all other templates."""
    if HARD.fullmatch(row["expression"]):
        return verified(row, text)
    return working_non_hard(row, text)


def build_expanded_partials(result_root, train_rows, seed=42):
    """Collect one verbatim strictly verified model completion per dev question from archived T40/T43/T39 runs."""
    from group_recipes import holdout_ids

    held = set(holdout_ids(train_rows))
    dev = {row["id"]: row for row in train_rows if row["id"] not in held}
    if len(dev) != 1500:
        raise ValueError(f"Expected 1,500 non-holdout dev questions, found {len(dev)}")

    def rank(key, namespace):
        return sha256(f"{seed}|{namespace}|{key}".encode()).digest()

    chosen = {}
    t40_sft = result_root / "configs" / T40_RUN / "sft-examples.jsonl"
    for line in t40_sft.read_text().splitlines():
        item = json.loads(line)
        tid = item["id"]
        if tid not in dev:
            raise ValueError(f"T40 SFT example outside dev split: {tid}")
        if verified_working(dev[tid], item["completion"]):
            chosen[tid] = {"id": tid, "expression": dev[tid]["expression"],
                           "completion": item["completion"], "source_run": f"{T40_RUN}/sft-examples"}

    rollout_sources = (
        (f"{T40_RUN}/grpo", result_root / "logs" / T40_RUN / "grpo/groups.jsonl"),
        (f"{T43_RUN}/grpo", result_root / "logs" / T43_RUN / "groups.jsonl"),
        (f"{UNIFORM}/grpo", result_root / "logs" / UNIFORM / "grpo/groups.jsonl"),
    )
    candidates = {}
    for label, gpath in rollout_sources:
        if not gpath.is_file():
            continue
        for line in gpath.read_text().splitlines():
            group = json.loads(line)
            tid = group["train_id"]
            if tid not in dev or tid in chosen:
                continue
            row = dev[tid]
            for draw in group["draws"]:
                if draw.get("base") != 1:
                    continue
                text = draw["completion"]
                if not verified_working(row, text):
                    continue
                score = (rollout_sources.index((label, gpath)), rank(text, "t45-trace"))
                if tid not in candidates or score < candidates[tid][0]:
                    candidates[tid] = (score, {"id": tid, "expression": row["expression"],
                                               "completion": text, "source_run": label})
    for tid, (_, item) in candidates.items():
        chosen[tid] = item
    ordered = [chosen[tid] for tid in sorted(chosen, key=lambda key: rank(key, "t45-order"))]
    return ordered


def load_and_verify_expanded_partials(path, train_rows, expected_sha256=None):
    """Load and independently verify every verbatim trace, template count, and holdout isolation."""
    from collections import Counter
    from group_recipes import holdout_ids, template_of, TEMPLATES

    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Expanded partials corpus SHA-256 mismatch: {digest} != {expected_sha256}")
    held = set(holdout_ids(train_rows))
    dev = {row["id"]: row for row in train_rows if row["id"] not in held}
    examples = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    seen = set()
    for item in examples:
        tid = item["id"]
        if tid in seen or tid not in dev:
            raise ValueError(f"Duplicate or non-dev training ID in expanded corpus: {tid}")
        seen.add(tid)
        row = dev[tid]
        if item["expression"] != row["expression"]:
            raise ValueError(f"Expression mismatch for {tid}")
        if not verified_working(row, item["completion"]):
            raise ValueError(f"Unverified completion for {tid}")
    by_template = Counter(template_of(item["expression"]) for item in examples)
    by_source = Counter(item.get("source_run", "unknown") for item in examples)
    summary = {
        "examples": len(examples),
        "sha256": digest,
        "by_template": {t: by_template[t] for t in TEMPLATES},
        "by_source": dict(sorted(by_source.items())),
    }
    return examples, summary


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
