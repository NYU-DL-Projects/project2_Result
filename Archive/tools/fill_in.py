"""Fill-in collection shared by the Level-2 trace formats that rewrite T61's last `DD * DD - DD` step.

A clean adapter (T61 for T65 and T116; T116 for T120; T115 for T121) answers the unchanged training prompt. The format
keeps some of its opening lines (its partial products, or a one-line product when a factor ends in 0) and continues
the assistant turn one numeric blank at a time. A format module supplies the shape:
  NAME, ORDER, SHAPE_KEY, CORPUS_TITLE           identifiers and the adoption counter's key
  keep_draft(expression)                         keep the adapter's own draft unchanged for this question
  opening(expression, draft)                     the prefix up to the first blank, or None
  next_prefix(expression, prefix, values)        the prefix up to the next blank, given the numbers filled so far, or
                                                 None when the newest value breaks the format; the last blank follows
                                                 `FINAL: `
  hard_shape(row, text)                          the surface shape of a finished trace ending in the supplied label
  parent_corpus(root, source_id)                 the T61 corpus on Drive (the engine's own when the source is T61)
Optional settings (absent in T65 and T116, whose collection is unchanged):
  STRICT_BLANKS       a blank before the last must end at a line break; an unfinished 8-token run is not a value
  MAX_BLANKS          blanks allowed, the one after `FINAL: ` included (default 12); candidates still open are dropped
  MAX_TARGET_TOKENS   longest kept trace in tokens, including the end-of-turn token; longer ones are dropped
  ROUNDS              the sampling rounds (default `ROUNDS` below); T120 and T121 add a last one
  PARENT_FALLBACK     a hard question no round covers keeps its T61 trace if that trace has the format's shape
  SOURCE_CORPORA      run IDs whose saved SFT corpora are read before any sampling, in this order; a hard trace that
                      has the format's shape covers its question (T122, T123). Their files sit beside the T61 corpus.
The engine only joins copied text: the values it inserts are numbers the model wrote earlier in the same reply,
input operands or constants chosen by the format, never values computed here.

Level-2 rules (Sorry-Monkey's line): traces are kept by surface shape and an exact match between the final answer and
the supplied train.csv label. No intermediate value is computed in this module or in a format module; the tests
parse their sources and reject arithmetic operators and numeric builtins.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from clean_trace_filter import HARD, format_only_non_hard, trace_rank
from group_recipes import TEMPLATES, prompt_for, template_of
from group_workflow import read_rows, write_json

PARENT_TASK = "T61"
T61_CORPUS_SHA256 = "6217d53683057fb654633211c947fa83d79f0bf68479e3719a36732e07327903"
T61_RUN = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
# Each round samples the still uncovered hard questions: (draws per question, temperature; 0 means greedy).
ROUNDS = ((1, 0.0), (8, 0.7), (16, 1.0))
SEQUENCES_PER_CALL = 64
BLANK_TOKENS = 8  # New tokens allowed for one numeric blank.
MAX_BLANKS = 12  # Default for formats that do not set their own; still-open candidates are then dropped.
COVERAGE_GATE = 250  # Minimum DD * DD - DD questions in the new shape (of 300) before training starts.
SFT_GATE = 285  # Minimum SFT-only validation score before the GRPO stage starts.
CORPUS_FILE = "sft-examples.jsonl"
SUM_LINE = re.compile(r"(\d+) \+ (\d+) = (\d+)")
DIRECT_LINE = re.compile(r"(\d+) \* (\d+) = (\d+)")
DIGITS = re.compile(r"\d+")
BLANK = re.compile(r"(\d+)")
BLANK_LINE = re.compile(r"(\d+)(?:\n|$)")
BLANK_STRICT = re.compile(r"([0-9]+)[ \t\r]*\n")  # ASCII digits; spaces before the break as `_normalize_lines`.


def direct_product(expression, line):
    """Result text of a one-line product of the two factors, allowed only when one of them ends in 0, or None."""
    a, b, _ = HARD.fullmatch(expression).groups()
    match = DIRECT_LINE.fullmatch(line)
    if not match or sorted(match.groups()[:2]) != sorted((a, b)) or not (a.endswith("0") or b.endswith("0")):
        return None
    return match[3]


def head(expression, text):
    """T61's own opening lines up to the product and the number they end in, or (None, None).

    Three stripped lines ending in a sum (the partial products), or the one-line product when a factor ends in 0.
    """
    lines = [line.strip() for line in text.split("\n")]
    total = SUM_LINE.fullmatch(lines[2]) if len(lines) >= 3 else None
    if total:
        return "\n".join(lines[:3]), total[3]
    product = direct_product(expression, lines[0])
    return (lines[0], product) if product is not None else (None, None)


def accepted(fmt, row, text):
    """Keep a training completion: the format's shape and the parsed final answer equals the supplied label."""
    from reward import INVALID, parse_answer

    if not HARD.fullmatch(row["expression"]):
        return format_only_non_hard(row, text)
    answer = parse_answer(text)
    return answer != INVALID and answer == int(row["answer"]) and fmt.hard_shape(row, text)


def shaped(fmt, expression, text):
    """Whether a `DD * DD - DD` completion has the format's shape. Reads no label: its own final answer stands in."""
    from reward import INVALID, parse_answer

    answer = parse_answer(text)
    return answer != INVALID and fmt.hard_shape({"expression": expression, "answer": str(answer)}, text)


def blank(text, last=False, strict=False):
    """The number the model wrote into a blank, or None. It must end at a line break; the final one must end the reply.

    Without `strict`, the end of the generated text also ends a value (T65 and T116 collected this way).
    """
    match = BLANK.fullmatch(text.strip()) if last else (BLANK_STRICT if strict else BLANK_LINE).match(text)
    return match[1] if match else None


def is_t61_corpus(path):
    """True for the archived T61 corpus, or for a completed T61 run's own SFT examples matching the hash it recorded.

    T130 rebuilds the whole chain from T36, so its T121 stage reads the new T61 run's corpus rather than the archive.
    """
    path = Path(path)
    if not path.is_file():
        return False
    digest = sha256(path.read_bytes()).hexdigest()
    if digest == T61_CORPUS_SHA256 and path.parent.name == T61_RUN:
        return True  # The archived corpus, in the archived T61's folder (tests also load it from there).
    meta = path.parent / "run.json"
    if path.name != "sft-examples.jsonl" or not meta.is_file():
        return False
    record = json.loads(meta.read_text())
    return (record.get("task") == "T61" and record.get("status") == "complete"
            and (record.get("sft_corpus") or {}).get("sha256") == digest)


def load_parent(path):
    """T61's verbatim SFT traces by training ID: the archived corpus or a completed T61 run's own."""
    if not is_t61_corpus(path):
        raise ValueError(f"{path} is not a T61 corpus")
    return {item["id"]: item["completion"] for item in map(json.loads, Path(path).read_text().splitlines())}


def parent_corpus(root, source_id):
    """The T61 run's saved SFT examples on Drive."""
    path = Path(root) / "configs" / source_id / "sft-examples.jsonl"
    if not is_t61_corpus(path):
        raise FileNotFoundError(f"Place the T61 corpus (SHA-256 {T61_CORPUS_SHA256}) at {path}")
    return path


def lineage_parent_corpus(root, source_id):
    """The T61 corpus a source run was built on: follow the runs' `source_run` records back to the T61 corpus."""
    run = source_id
    for _ in range(8):
        record = json.loads((Path(root) / "configs" / run / "run.json").read_text())
        run = record["source_run"]
        path = Path(root) / "configs" / run / "sft-examples.jsonl"
        if is_t61_corpus(path):
            return path
    raise FileNotFoundError(f"No T61 corpus in the lineage of {source_id}")


def hard_ids(rows):
    return [row["id"] for row in rows if HARD.fullmatch(row["expression"])]


def build_corpus(fmt, rows, parent, found, seed=42):
    """T61's traces for the five unchanged templates, the collected trace for each covered hard question.

    With the format's PARENT_FALLBACK, an uncovered hard question keeps its T61 trace when that trace has the shape.
    """
    fallback = getattr(fmt, "PARENT_FALLBACK", False)
    examples = []
    for row in rows:
        key = row["id"]
        if HARD.fullmatch(row["expression"]):
            if key in found:
                text = found[key]["completion"]
                source = found[key].get("source", f"fill-in round {found[key]['round']}")
            elif fallback and key in parent and accepted(fmt, row, parent[key]):
                text, source = parent[key], "T61 corpus"
            else:
                continue
        elif key in parent and accepted(fmt, row, parent[key]):
            text, source = parent[key], "T61 corpus"
        else:
            continue
        examples.append({"id": key, "expression": row["expression"], "completion": text, "source": source})
    examples.sort(key=lambda item: trace_rank(seed, fmt.ORDER, item["id"]))
    return examples


def coverage(rows, examples):
    totals = Counter(template_of(row["expression"]) for row in rows)
    kept = Counter(template_of(item["expression"]) for item in examples)
    hard = kept["DD * DD - DD"]
    return {"examples": len(examples), "gate": COVERAGE_GATE, "gate_passed": hard >= COVERAGE_GATE,
            "by_template": {t: {"questions": totals[t], "examples": kept[t]} for t in TEMPLATES}}


def load_examples(fmt, train_rows, path):
    """Re-check every saved example before SFT. Returns the examples and a corpus summary."""
    by_id = {row["id"]: row for row in train_rows}
    payload = Path(path).read_bytes()
    examples = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    ids = [item["id"] for item in examples]
    if not examples or len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
        raise ValueError(f"The {fmt.NAME} corpus needs unique train.csv IDs")
    for item in examples:
        row = by_id[item["id"]]
        if item["expression"] != row["expression"] or not accepted(fmt, row, item["completion"]):
            raise ValueError(f"{fmt.NAME} example {item['id']} fails the Level-2 filter")
    counts = Counter(template_of(item["expression"]) for item in examples)
    sources = Counter("T61 corpus" if item["source"] == "T61 corpus" else
                      "saved corpus" if item["source"].startswith("corpus ") else "fill-in" for item in examples)
    return examples, {"examples": len(examples), "by_template": {t: counts[t] for t in TEMPLATES},
                      "sources": dict(sources), "filter_policy": "final_answer_only_plus_surface_format",
                      "file_sha256": sha256(payload).hexdigest()}


def adoption(fmt, rows, traces_path):
    """Greedy `DD * DD - DD` completions written in the format's shape. Reads no label."""
    expressions = {row["id"]: row["expression"] for row in rows}
    counts = Counter()
    for line in Path(traces_path).read_text().splitlines():
        item = json.loads(line)
        expression = expressions[item["id"]]
        if HARD.fullmatch(expression):
            counts.update({"questions": 1, fmt.SHAPE_KEY: shaped(fmt, expression, item["completion"]),
                           "unfinished": not item.get("finished", True)})
    return {"DD * DD - DD": {key: int(counts[key]) for key in ("questions", fmt.SHAPE_KEY, "unfinished")}}


def keep(fmt, row, text, tokens):
    """Whether a collected completion enters the corpus: within the format's token budget, if any, and accepted."""
    limit = getattr(fmt, "MAX_TARGET_TOKENS", None)  # The end-of-turn token counts toward it.
    return text is not None and (limit is None or tokens <= limit) and accepted(fmt, row, text)


def target_tokens(tok, text):
    """Tokens of a training target as the model generates it, including the end-of-turn token."""
    return len(tok(text, add_special_tokens=False)["input_ids"]) + 1


def _generate(model, tok, texts, temperature, max_new_tokens):
    """Continue each chat-formatted text. Returns (continuation, finished) pairs in order."""
    import torch
    from transformers import GenerationConfig
    from group_model import completion_length

    sampled = temperature > 0
    config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=sampled,
                              temperature=temperature if sampled else None, top_p=1.0 if sampled else None,
                              top_k=None, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                              eos_token_id=tok.eos_token_id)
    results = []
    for start in range(0, len(texts), SEQUENCES_PER_CALL):
        inputs = tok(texts[start:start + SEQUENCES_PER_CALL], padding=True, add_special_tokens=False,
                     return_tensors="pt").to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, generation_config=config, use_cache=True)
        generated = ids[:, inputs["input_ids"].shape[1]:]
        for tokens, text in zip(generated.tolist(), tok.batch_decode(generated, skip_special_tokens=True), strict=True):
            results.append((text, completion_length(tokens, {tok.eos_token_id})[1]))
    return results


def fill_in(fmt, model, tok, rows, temperature):
    """One fill-in draw per row: T61's own opening, then the format's blanks. Returns candidate dicts."""
    chats = [tok.apply_chat_template(prompt_for(row["expression"], "one_step_per_line"), tokenize=False,
                                     add_generation_prompt=True) for row in rows]
    drafts = _generate(model, tok, chats, temperature, 128)
    candidates = [{"draft": text, "finished": finished, "completion": None} for text, finished in drafts]
    active = []
    for index, (row, candidate) in enumerate(zip(rows, candidates, strict=True)):
        if fmt.keep_draft(row["expression"]):
            candidate["completion"] = candidate["draft"] if candidate["finished"] else None
            continue
        prefix = fmt.opening(row["expression"], candidate["draft"])
        if prefix is not None:
            candidate.update(prefix=prefix, values=[])
            active.append(index)
    strict = getattr(fmt, "STRICT_BLANKS", False)
    for _ in range(getattr(fmt, "MAX_BLANKS", MAX_BLANKS)):
        if not active:
            break
        replies = _generate(model, tok, [chats[i] + candidates[i]["prefix"] for i in active], temperature, BLANK_TOKENS)
        still = []
        for index, (text, finished) in zip(active, replies, strict=True):
            last = candidates[index]["prefix"].endswith("FINAL: ")
            value = blank(text, last=last, strict=strict)
            if value is None or (last and not finished):
                continue
            candidate = candidates[index]
            if last:
                candidate["completion"] = candidate["prefix"] + value
                continue
            candidate["values"].append(value)
            prefix = fmt.next_prefix(rows[index]["expression"], candidate["prefix"], candidate["values"])
            if prefix is None:  # The value breaks the format; the candidate is dropped.
                continue
            candidate["prefix"] = prefix
            still.append(index)
        active = still
    return candidates


def collect(fmt, kit, adapter, parent_path, output, seed):
    """Cover the hard training questions from saved corpora, then by fill-in with the adapter; save the corpus."""
    from peft import PeftModel
    from transformers import set_seed
    from group_model import load_model

    rows = read_rows(kit / "train.csv")
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != 1800:
        raise ValueError("Expected the 1,800 unique course training IDs")
    parent = load_parent(parent_path)
    pending = hard_ids(rows)
    print(f"Hard questions to fill in: {len(pending)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    found, rounds, saved = {}, [], {}
    for run in getattr(fmt, "SOURCE_CORPORA", ()):  # Saved corpora of clean runs, beside the T61 corpus on Drive.
        path = Path(parent_path).parents[1] / run / CORPUS_FILE
        payload = path.read_bytes()
        saved[run] = {"sha256": sha256(payload).hexdigest(), "covered": 0}
        for item in map(json.loads, payload.decode().splitlines()):
            row = by_id.get(item["id"])
            if (row and item["id"] in pending and item["id"] not in found and item["expression"] == row["expression"]
                    and accepted(fmt, row, item["completion"])):
                found[item["id"]] = {"completion": item["completion"], "round": 0, "source": f"corpus {run}"}
                saved[run]["covered"] += 1
        print(json.dumps({"corpus": run, **saved[run], "total": len(found)}), flush=True)
    model = tok = None
    with (output / "candidates.jsonl").open("x") as stream:
        for number, (draws, temperature) in enumerate(getattr(fmt, "ROUNDS", ROUNDS), 1):
            todo = [key for key in pending if key not in found]
            if not todo:
                break
            if model is None:
                base, tok = load_model("auto")
                model = PeftModel.from_pretrained(base, str(adapter)).eval()
                model.requires_grad_(False)
            set_seed(seed + 6500 + number)
            batch = [by_id[key] for key in todo for _ in range(draws)]
            for row, candidate in zip(batch, fill_in(fmt, model, tok, batch, temperature), strict=True):
                text = candidate["completion"]
                tokens = None if text is None else target_tokens(tok, text)
                kept = keep(fmt, row, text, tokens)
                stream.write(json.dumps({"id": row["id"], "round": number, "temperature": temperature,
                                         "draft": candidate["draft"], "draft_finished": candidate["finished"],
                                         "completion": text, "tokens": tokens, "accepted": kept}) + "\n")
                if kept and row["id"] not in found:
                    found[row["id"]] = {"completion": text, "round": number}
            stream.flush()
            rounds.append({"round": number, "draws": draws, "temperature": temperature, "questions": len(todo),
                           "covered": len(found)})
            print(json.dumps(rounds[-1]), flush=True)
    examples = build_corpus(fmt, rows, parent, found, seed)
    (output / CORPUS_FILE).write_text("".join(json.dumps(item, ensure_ascii=True) + "\n" for item in examples))
    report = {**coverage(rows, examples), "hard_questions": len(pending), "rounds": rounds,
              **({"saved_corpora": saved} if saved else {}),
              **({"hard_from_parent": sorted(item["id"] for item in examples
                                             if HARD.fullmatch(item["expression"]) and item["source"] == "T61 corpus")}
                 if getattr(fmt, "PARENT_FALLBACK", False) else {}),
              "adapter_sha256": sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
              "parent_corpus_sha256": sha256(Path(parent_path).read_bytes()).hexdigest()}
    write_json(output / "coverage.json", report)
    print(json.dumps({key: report[key] for key in ("examples", "gate_passed", "by_template")}, indent=2), flush=True)
    return report


def main(fmt):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect"])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--parent-corpus", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    collect(fmt, args.kit, args.adapter, args.parent_corpus, args.output, args.seed)
