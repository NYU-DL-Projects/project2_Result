"""Colab setup, Drive run lineage and checked exports for the Project 2 notebooks."""

import ast
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from math import comb
from pathlib import Path
import random
import re
import runpy
from shutil import copyfile, copytree
import subprocess
import sys
import time
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from group_recipes import (CHANGES, DATA_SOURCES, DESCRIPTIONS, EVALUATION_PARAMETERS, FOCUSED_REPLAY_TASKS, MULTIPLY_SUBTRACT_FOCUS_TASKS, FORMAT_BASES, FORMAT_PROBES, FORMAT_TASKS, FRESH_TRACE_OVERRIDES, RECIPE_SFT_EPOCHS, RUN_EVALUATIONS, SEED_PAIRED_TASKS, FRESH_FROM_SOURCE, FULL_MAIN_POOLS,
                           GROUP_NAMES, GROUPS, HOLDOUT_PER_TEMPLATE, HOLDOUT_SEED, MAIN_REWARD_ARMS,
                           Q32_SAMPLES, Q32_SEED, REFERENCE_REWARD_TASKS, SCRIPT_SCHEDULE_SLOTS, SFT_SCREEN_TASKS, SCRIPT_TRACE_SEEDS, SCRIPT_TRACE_TASKS, SFT_CONTINUATIONS, STEP_ARMS, STEP_TASKS, TWO_STAGE_POOLS, shaped_group, step_pool,
                           CONDITIONAL_MULTIPLICATION, CONDITIONAL_PROMPT, PROMPT_TEMPLATES, Q05_PROMPTS, SFT_EVALUATIONS, SFT_SETTINGS, SOURCE_REQUIRED, SOURCES, TEMPLATES,
                           WARM_STARTS, allocate_run, controls_for, continuation_examples, difficulty_pool,
                           fit_to_pool, holdout_ids, preceding_task, recipe, rft_examples, stage_steps, template_of,
                           training_pool)


TOOLS = ("group_recipes.py", "group_model.py", "group_workflow.py")
COURSE_CODE = ("baseline.py", "reward.py", "requirements.txt")
# Original course files recorded in result/manifests/starter-inventory.json.
COURSE = {
    "baseline.py": "a2c29325d8790dc055e6b4c9f8eba487816b46cc3073794dec1ffdea1bcc1284",
    "reward.py": "2230f95ef6b24b0a17a1f07a4ece3fb43585f52d354d0ee8ac76fca83982e9db",
    "requirements.txt": "20d0643050fe6ed5b33c2bd7cc4187245ab1df8c3c05faacbac313843bd73df9",
    "train.csv": "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6",
    "validation.csv": "0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731",
    "test.csv": "f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896",
    "sample_submission.csv": "8ed3e0255c3d571a26ee80f5bae8130816a1700147b72400639697ecf9c478e8",
}


def drive_results():
    mount = Path("/content/drive")
    project = mount / "MyDrive" / "DL_Project2"
    if not mount.is_mount() or not project.is_dir():
        raise RuntimeError("Mount Google Drive and confirm that MyDrive/DL_Project2 exists")
    return project / "result"


def course_inputs(tools_dir, project, upload):
    cwd = Path.cwd()
    locations = (tools_dir.parent / "project2_starterkit", cwd / "project2_starterkit",
                 cwd / "Archive" / "project2_starterkit", project / "Archive" / "project2_starterkit",
                 cwd / "project2_data", tools_dir.parent.parent / "project2_data",
                 project / "project2_data", Path("/content/project2-course"), cwd)
    found = {}
    for folder in locations:
        for name, digest in COURSE.items():
            file = folder / name
            if name not in found and file.is_file() and sha256(file.read_bytes()).hexdigest() == digest:
                found[name] = file
        if len(found) == len(COURSE):
            break
    if len(found) == len(COURSE) and len({p.parent for p in found.values()}) == 1:
        return next(iter(found.values())).parent.resolve()
    # Only named, hash-matched course inputs are staged on the Colab runtime.
    kit = Path("/content/project2-course")
    kit.mkdir(parents=True, exist_ok=True)
    for name, file in found.items():
        if file.resolve() != (kit / name).resolve():
            copyfile(file, kit / name)
    missing = set(COURSE) - set(found)
    if missing:
        print("Select the original student ZIP. Missing course inputs:", ", ".join(sorted(missing)))
        uploaded = upload()
        for name, data in uploaded.items():
            if not name.lower().endswith(".zip"):
                continue
            with ZipFile(BytesIO(data)) as archive:
                for info in archive.infolist():
                    leaf = Path(info.filename).name
                    if leaf in missing:
                        content = archive.read(info)
                        if sha256(content).hexdigest() == COURSE[leaf]:
                            (kit / leaf).write_bytes(content)
                            missing.remove(leaf)
    if missing:
        raise ValueError(f"Missing verified course inputs: {sorted(missing)}")
    return kit


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def split_rows(kit, split):
    """Rows of a course split in file order. The holdout is the fixed subset of train.csv kept for selection."""
    if split == "holdout":
        rows = read_rows(kit / "train.csv")
        keep = set(holdout_ids(rows))
        return [row for row in rows if row["id"] in keep]
    return read_rows(kit / f"{split}.csv")


# These exact completed C runs predate the shared G-group T38 registration.
LEGACY_T39_RUN_IDS = ('12-04-10-15_C_sft-grpo-T38-fromT36-uniform', '12-04-11-14_C_sft-grpo-T38-fromT36-targeted')

def source_run(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"Supply one exact Drive run ID, received {name!r}")
    folder = root / "configs" / name
    meta = folder / "run.json"
    if meta.is_file():
        record = json.loads(meta.read_text())
        if record.get("run_id") != name or record.get("schema") != 1:
            raise ValueError(f"Unknown run record for {name}")
        if name in LEGACY_T39_RUN_IDS and (record["task"], record["group"], record["from_task"]) == ("T38", "C", "T36"):
            return {**record, "original_task": "T38", "task": "T39"}
        return record
    # The original standalone course-baseline runs predate run.json.
    standalone = name.endswith("_T00_grpo-r8") or re.fullmatch(
        r"\d{2}-\d{2}-\d{2}-\d{2}_A_baseline-optimization-T00-fromT00-grpo-r8(?:-r\d+)?", name)
    if standalone and (folder / "train-command.json").is_file():
        cmd = json.loads((folder / "train-command.json").read_text())
        flags = dict(zip(cmd[2::2], cmd[3::2], strict=True))
        if (cmd[:2] == ["baseline.py", "train"] and int(flags["--steps"]) == 150
                and int(flags["--rank"]) == 8 and float(flags["--lr"]) == 2e-5
                and all(sha256((folder / f).read_bytes()).hexdigest() == COURSE[f] for f in COURSE_CODE)):
            return {"run_id": name, "task": "T00", "status": "complete", "kind": "training",
                    "prompt": "starter", "legacy": True, "seed": int(flags.get("--seed", 42))}
    if (name.endswith("_Q00_frozen") or re.fullmatch(
            r"\d{2}-\d{2}-\d{2}-\d{2}_A_baseline-optimization-Q00-fromQ00-frozen-greedy(?:-r\d+)?", name)):
        predictions = root / "evaluations" / "validation" / name / "predictions.csv"
        if predictions.is_file() and predictions.with_suffix(".jsonl").is_file():
            return {"run_id": name, "task": "Q00", "status": "complete", "kind": "evaluation",
                    "prompt": "starter", "legacy": True, "seed": None}
    raise ValueError(f"Cannot identify the source run {name} from its Drive configuration")


def final_adapter(root, record):
    if (record["kind"] != "training" or record["task"] not in CHANGES or record["status"] != "complete"
            or record.get("sft_only")):  # A node-11 screen stops after SFT and has no final adapter.
        raise ValueError("Select a completed GRPO training run for the final adapter")
    return checked_adapter(root, record["run_id"], "adapter")


def checked_adapter(root, name, subfolder):
    folder = root / "checkpoints" / name / subfolder
    config = json.loads((folder / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != "Qwen/Qwen2.5-0.5B-Instruct":
        raise ValueError(f"Unexpected base model for {folder}")
    if not (folder / "adapter_model.safetensors").stat().st_size:
        raise ValueError(f"Empty adapter weights at {folder}")
    return folder


def average_adapters(folders, output, root=None):
    """Average LoRA adapters of one training run element-wise (A and B matrices alike) into `output`; Q34 (node 11).
    Checkpoints of one run share their initialisation and lie close together, so this approximates the average of
    their weight updates while keeping the adapter's size."""
    from safetensors.torch import load_file, save_file

    if len(folders) < 2:
        raise ValueError("Averaging needs at least two adapters")
    configs = {(folder / "adapter_config.json").read_text() for folder in folders}
    tensors = [load_file(str(folder / "adapter_model.safetensors")) for folder in folders]
    if len(configs) != 1 or any(t.keys() != tensors[0].keys() or any(
            (t[k].shape, t[k].dtype) != (tensors[0][k].shape, tensors[0][k].dtype) for k in t) for t in tensors):
        raise ValueError("Only adapters with the same configuration and tensors can be averaged")
    averaged = {k: (sum(t[k].float() for t in tensors) / len(tensors)).to(tensors[0][k].dtype) for k in tensors[0]}
    output.mkdir(parents=True, exist_ok=False)
    save_file(averaged, str(output / "adapter_model.safetensors"), metadata={"format": "pt"})
    copyfile(folders[0] / "adapter_config.json", output / "adapter_config.json")
    write_json(output / "averaged-from.json", [str(folder.relative_to(root) if root else folder) for folder in folders])
    return output


# GPUs T130's chain may train on: the user asked for an A100 only, then allowed an L4 as well (December 10).
CLEAN_ROOT_GPUS = ("A100", "L4")
# T130's notebook rebuilds T129's lineage from T36 without reading Q11: (group, task, change, seed, archived run of the
# same step, paired as its control), each stage starting from the run before it.
CLEAN_ROOT_CHAIN = (
    ("C", "T60", "fresh-partials", 42, "12-05-23-28_C_sft-grpo-T60-fromT36-clean-partials"),
    ("C", "T61", "fresh-root", 42, "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"),
    ("E", "T115", "fresh-seed43", 43, "12-07-22-30_E_training-curriculum-T115-fromT61-seed43"),
    ("C", "T121", "fresh-root", 42, "12-09-03-23_C_sft-grpo-T121-fromT115-recollected"),
)


def completed_run(root, task, source_id, change, seed):
    """The latest usable run of `task` from `source_id` under `change` and `seed` on Drive, or None.

    Usable: complete, the recipe unchanged, trained only on GPUs in CLEAN_ROOT_GPUS (the user's instruction for T130),
    and with the adapter and GRPO log the next stage reads. Resumption is per task: a task interrupted midway starts over.
    """
    found = []
    for meta in (root / "configs").glob(f"*-{task}-from*/run.json"):
        record = json.loads(meta.read_text())
        name = record.get("run_id")
        if (record.get("task"), record.get("source_run"), record.get("change"), record.get("seed"),
                record.get("status")) != (task, source_id, change, seed, "complete") or record.get("parameter_overrides"):
            continue
        stats = list((root / "logs" / name).glob("*/stats.json"))
        if not stats or not all(any(gpu in json.loads(p.read_text()).get("gpu", "") for gpu in CLEAN_ROOT_GPUS)
                                for p in stats):
            continue
        needed = [root / "checkpoints" / name / "adapter/adapter_model.safetensors", root / "logs" / name / "grpo/groups.jsonl"]
        if task == "T121":
            needed.append(root / "checkpoints" / name / "sft-adapter/adapter_model.safetensors")
        if all(path.is_file() for path in needed):
            found.append((record.get("started_at", ""), name))
    return max(found)[1] if found else None


def clean_root_lineage(root, run_id):
    """The rebuilt chain ending at this T121, by task, if each step matches CLEAN_ROOT_CHAIN back to T36; else None.

    T130 loads the T121's own SFT adapter, so its `sft_run` must be itself, and the T60 must have left Q11 unread.
    """
    from clean_lineage import FRESH_PARTIALS, T36_RUN
    runs = {}
    for _, task, change, seed, _ in reversed(CLEAN_ROOT_CHAIN):
        try:
            record = source_run(root, run_id)
        except ValueError:  # A run missing on Drive leaves the lineage unproven.
            return None
        if (record["task"], record.get("change"), record.get("seed"), record.get("status")) != (task, change, seed, "complete"):
            return None
        if task == "T121" and record.get("sft_run") != run_id:
            return None
        if task == "T60" and (change != FRESH_PARTIALS or (record.get("collection") or {}).get("q11_archive_read") is not False):
            return None
        runs[task] = run_id
        run_id = record.get("source_run")
    return runs if run_id == T36_RUN else None


def clean_root_chain(kit):
    """Run T60 -> T61 -> T115 seed 43 -> T121 from T36 without Q11; a stage already complete on Drive is reused."""
    from clean_lineage import T36_RUN, t36_groups, teacher
    from clean_trace_filter import T35_BIN_RUN, T35_REF_RUN
    root, source, runs = drive_results(), T36_RUN, {}
    # Preflight: every archived input the chain reads, checked before the first stage starts.
    missing = [] if t36_groups(root).is_file() else [str(t36_groups(root))]
    try:
        teacher(root)
    except FileNotFoundError as exc:
        missing.append(str(exc))
    missing += [f"{run} holdout predictions" for run in (T35_REF_RUN, T35_BIN_RUN)
                if not list((root / "evaluations/holdout" / run / "grpo").glob("step-*/predictions.jsonl"))]
    missing += [f"{run} validation predictions" for *_, run in CLEAN_ROOT_CHAIN
                if not (root / "evaluations/validation" / run / "predictions.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"T130's chain needs these inputs on Drive: {missing}")
    for group, task, change, seed, control in CLEAN_ROOT_CHAIN:
        done = completed_run(root, task, source, change, seed)
        if done is None:
            done = run_task(group, task, kit, seed=seed, source_id=source, control_ids=[control], change=change)["run_id"]
        runs[task] = source = done
        print(f"{task}: {done}", flush=True)
    if clean_root_lineage(root, source) != {task: runs[task] for task in ("T121", "T115", "T61", "T60")}:
        raise RuntimeError(f"{source} is not the end of the chain rebuilt from T36 without Q11")
    return runs


def sft_owner(root, record):
    if record["task"] not in WARM_STARTS or record["kind"] != "training":
        raise ValueError("Select the T03 or T25 run that saved the supervised adapter")
    owner = source_run(root, record["sft_run"])
    if owner["task"] != record["task"] or owner["sft_run"] != owner["run_id"]:
        raise ValueError(f"Inconsistent {record['task']} supervised-stage lineage")
    return owner["run_id"], checked_adapter(root, owner["run_id"], "sft-adapter")


def branch_gate_problem(task, formatter, adoption):
    """Why a routed format's GRPO may not start after SFT, or None (formats without BRANCH_GATE always pass).

    Each branch's validation multiply-subtract completions must keep that branch's shape at least BRANCH_GATE of the
    time, and at most MAX_NO_PRODUCT may have no readable product (T125; T122's SFT had not learnt its minority branch).
    """
    floor = getattr(formatter, "BRANCH_GATE", None)
    if floor is None:
        return None
    branches = adoption["DD * DD - DD"]["branches"]
    for branch in ("borrow", "no_borrow"):
        counts = branches[branch]
        if counts["questions"] == 0 or counts["in_shape"] < floor * counts["questions"]:
            return (f"{task} SFT kept the {branch} branch's shape on {counts['in_shape']}/{counts['questions']} "
                    f"validation questions, below the pre-registered {floor:.0%}")
    if branches["no_product"]["questions"] > formatter.MAX_NO_PRODUCT:
        return f"{task} SFT wrote no readable product on {branches['no_product']['questions']} validation questions"
    return None


SPLIT_SIZES = {"train": 1800, "validation": 300, "holdout": 300, "test": 600}


def audit_predictions(kit, split, path):
    parser = runpy.run_path(str(kit / "reward.py"))
    gold = split_rows(kit, split)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Predictions must have the id,answer header")
        predicted = list(reader)
    traces = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
    truth_ids = [r["id"] for r in gold]
    expected_rows = SPLIT_SIZES[split]
    if (len(truth_ids) != expected_rows or len(set(truth_ids)) != expected_rows
            or [r["id"] for r in predicted] != truth_ids or [r["id"] for r in traces] != truth_ids):
        raise ValueError("Row count, uniqueness or ID order mismatch")
    for row, trace in zip(predicted, traces, strict=True):
        if parser["parse_answer"](trace["completion"]) != int(row["answer"]) or int(row["answer"]) != trace["prediction"]:
            raise ValueError(f"CSV answer and greedy trace disagree for {row['id']}")
    if split == "test":
        if [r["id"] for r in read_rows(kit / "sample_submission.csv")] != truth_ids:
            raise ValueError("Submission ID order differs from the course sample")
        return {"rows": len(predicted), "id_order_and_parser_verified": True}

    def score(pairs):
        correct = sum(a == b and b != parser["INVALID"] for a, b in pairs)
        invalid = sum(b == parser["INVALID"] for _, b in pairs)
        return {"rows": len(pairs), "correct": correct, "accuracy": correct / len(pairs),
                "invalid": invalid, "valid_wrong": len(pairs) - correct - invalid,
                "wrong_42": sum(b == 42 and a != 42 for a, b in pairs)}

    rows = [(g, int(g["answer"]), int(p["answer"])) for g, p in zip(gold, predicted, strict=True)]
    metrics = {level: score([(a, b) for g, a, b in rows if level == "all" or g["difficulty"] == level])
               for level in ("all", "easy", "medium", "hard")}
    metrics["templates"] = {t: score([(a, b) for g, a, b in rows if template_of(g["expression"]) == t])
                            for t in TEMPLATES}
    return metrics


def mcnemar_p_value(corrected, newly_missed):
    """Exact two-sided McNemar test: the smaller discordant count under Binomial(discordant pairs, 1/2)."""
    discordant = corrected + newly_missed
    if not discordant:
        return 1.0
    tail = sum(comb(discordant, k) for k in range(min(corrected, newly_missed) + 1))
    return min(1.0, 2 * tail / 2 ** discordant)


def paired(kit, reference, candidate, split="validation"):
    gold = split_rows(kit, split)
    old, new = read_rows(reference), read_rows(candidate)
    wins, losses = [], []
    for row, a, b in zip(gold, old, new, strict=True):
        if row["id"] != a["id"] or row["id"] != b["id"]:
            raise ValueError("Paired comparisons require identical validation IDs and order")
        correct_a = int(a["answer"]) == int(row["answer"])
        correct_b = int(b["answer"]) == int(row["answer"])
        if correct_b and not correct_a:
            wins.append(row["id"])
        if correct_a and not correct_b:
            losses.append(row["id"])
    return {"reference": str(reference), "candidate": str(candidate), "corrected": len(wins),
            "newly_missed": len(losses), "corrected_ids": wins, "newly_missed_ids": losses,
            "delta_percentage_points": 100 * (len(wins) - len(losses)) / len(gold),
            "mcnemar_p_value": mcnemar_p_value(len(wins), len(losses))}


FAILURES = ("truncated", "rejected_final_line", "wrong_answer")


def classify_failures(gold, traces, invalid):
    """Sort greedy outcomes by template. A completion without its own end token reached the token limit."""
    table = {t: {"rows": 0, "correct": 0, **dict.fromkeys(FAILURES, 0)} for t in (*TEMPLATES, "all")}
    outcomes = []
    for row, trace in zip(gold, traces, strict=True):
        if row["id"] != trace["id"]:
            raise ValueError("Failure analysis requires identical IDs and order")
        prediction = trace["prediction"]
        if prediction != invalid and prediction == int(row["answer"]):
            outcome = "correct"
        elif prediction != invalid:
            outcome = "wrong_answer"
        elif trace["finished"]:
            outcome = "rejected_final_line"
        else:
            outcome = "truncated"
        template = template_of(row["expression"])
        for key in (template, "all"):
            table[key]["rows"] += 1
            table[key][outcome] += 1
        outcomes.append({"id": row["id"], "template": template, "difficulty": row["difficulty"],
                         "outcome": outcome, "tokens": trace["tokens"]})
    return table, outcomes


def failure_report(kit, predictions, folder):
    """Write and print the failure table for validation traces that record their end-token status."""
    traces = [json.loads(line) for line in predictions.with_suffix(".jsonl").read_text().splitlines()]
    if not all("finished" in trace for trace in traces):
        print(f"{predictions} has no token counts; skipping its failure table", flush=True)
        return None
    invalid = runpy.run_path(str(kit / "reward.py"))["INVALID"]
    table, outcomes = classify_failures(read_rows(kit / "validation.csv"), traces, invalid)
    folder.mkdir(parents=True, exist_ok=True)
    columns = ["rows", "correct", *FAILURES]
    with (folder / "failures-by-template.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["template", *columns])
        writer.writerows([key, *(table[key][c] for c in columns)] for key in table)
    write_json(folder / "failures.json", {"predictions": str(predictions), "templates": table,
                                          "outcomes": outcomes})
    print_table(f"Greedy outcomes by template: {predictions}", ["template", *columns],
                [[key, *(table[key][c] for c in columns)] for key in table])
    return table


def error_traces(kit, split, predictions, limit=25):
    """Save every missed prediction with its full generated completion and print a readable preview."""
    trace_path = predictions.with_suffix(".jsonl")
    if split == "test" or not trace_path.is_file():
        return None
    gold = split_rows(kit, split)
    traces = [json.loads(line) for line in trace_path.read_text().splitlines()]
    if len(gold) != len(traces):
        raise ValueError(f"Trace count ({len(traces)}) does not match {split} rows ({len(gold)})")
    invalid = runpy.run_path(str(kit / "reward.py"))["INVALID"]
    errors = []
    for row, trace in zip(gold, traces, strict=True):
        if row["id"] != trace["id"]:
            raise ValueError("Error trace extraction requires identical IDs and order")
        pred = trace["prediction"]
        answer = int(row["answer"])
        if pred == invalid or pred != answer:
            errors.append({
                "id": row["id"], "template": template_of(row["expression"]), "difficulty": row["difficulty"],
                "expression": row["expression"], "gold": answer, "prediction": pred,
                "invalid": pred == invalid, "tokens": trace.get("tokens"), "finished": trace.get("finished"),
                "completion": trace.get("completion", ""),
            })
    by_template = {t: sum(item["template"] == t for item in errors) for t in TEMPLATES}
    jsonl_path = predictions.with_suffix(".errors.jsonl")
    jsonl_path.write_text("".join(json.dumps(item) + "\n" for item in errors))
    summary = {"split": split, "predictions": str(predictions), "total": len(gold), "errors": len(errors),
               "by_template": by_template, "examples": errors}
    write_json(predictions.with_suffix(".errors.json"), summary)
    if limit > 0:
        counts = ", ".join(f"{t}: {by_template[t]}" for t in TEMPLATES if by_template[t]) or "none"
        print(f"Error traces ({split}): {len(errors)}/{len(gold)} missed ({counts})", flush=True)
        for item in errors[:limit]:
            status = "INVALID" if item["invalid"] else str(item["prediction"])
            print(f"--- {item['id']} [{item['template']}] {item['expression']} = {item['gold']} "
                  f"| pred={status} | tokens={item['tokens']} finished={item['finished']} ---", flush=True)
            print(item["completion"], flush=True)
        if len(errors) > limit:
            print(f"... and {len(errors) - limit} more error traces saved in {jsonl_path}", flush=True)
    return summary


def print_table(title, header, rows):
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    print(title, flush=True)
    for line in (header, *rows):
        print("  ".join(str(cell).ljust(w) if i == 0 else str(cell).rjust(w)
                        for i, (cell, w) in enumerate(zip(line, widths))), flush=True)


def accuracy_line(label, metrics):
    parts = [f"{level} {metrics[level]['accuracy']:.1%} ({metrics[level]['correct']}/{metrics[level]['rows']})"
             for level in ("all", "easy", "medium", "hard")]
    return f"{label}: " + " | ".join(parts) + f" | invalid {metrics['all']['invalid']}"


def summarize_samples(kit, folder, samples, ids=None, split="train"):
    """Audit sampled completions of a split's questions and write per-question pass rates and per-template pass@k."""
    course = runpy.run_path(str(kit / "reward.py"))
    rows = read_rows(kit / f"{split}.csv")
    if ids is not None:
        rows = [row for row in rows if row["id"] in set(ids)]
    by_id = {row["id"]: row for row in rows}
    seen = defaultdict(list)
    for line in (folder / "completions.jsonl").read_text().splitlines():
        item = json.loads(line)
        row = by_id.get(item["id"])
        if row is None:
            raise ValueError(f"Unexpected sampled {split} ID {item['id']}")
        predicted = course["parse_answer"](item["completion"])
        correct = predicted != course["INVALID"] and predicted == int(row["answer"])
        if predicted != item["prediction"] or correct != item["correct"]:
            raise ValueError(f"Stored sample for {item['id']} disagrees with the course parser")
        seen[item["id"]].append(item)
    if set(seen) != set(by_id) or any(sorted(x["sample"] for x in v) != list(range(samples)) for v in seen.values()):
        raise ValueError(f"Each question needs exactly {samples} samples")
    questions = []
    for row in rows:
        items = seen[row["id"]]
        correct = sum(x["correct"] for x in items)
        questions.append({"id": row["id"], "template": template_of(row["expression"]),
                          "difficulty": row["difficulty"], "samples": samples, "correct": correct,
                          "pass_rate": correct / samples, "finished": sum(x["finished"] for x in items),
                          "invalid": sum(x["prediction"] == course["INVALID"] for x in items),
                          "mean_tokens": sum(x["tokens"] for x in items) / samples})
    with (folder / "pass-rates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(questions[0]))
        writer.writeheader()
        writer.writerows(questions)
    table = {}
    for key in (*TEMPLATES, "all"):
        group = [q for q in questions if key == "all" or q["template"] == key]
        if not group:
            continue
        table[key] = {"questions": len(group), "pass@1": sum(q["pass_rate"] for q in group) / len(group),
                      f"pass@{samples}": sum(q["correct"] > 0 for q in group) / len(group),
                      "pass_rate_0": sum(q["correct"] == 0 for q in group),
                      "pass_rate_1": sum(q["correct"] == samples for q in group),
                      "finished": sum(q["finished"] for q in group) / (samples * len(group)),
                      "invalid": sum(q["invalid"] for q in group)}
    write_json(folder / "pass-at-k.json", {"samples": samples, "templates": table})
    columns = list(table["all"])
    print_table(f"{split.capitalize()}-question pass rates ({samples} samples each)", ["template", *columns],
                [[key, *(round(v, 3) if isinstance(v, float) else v for v in table[key].values())]
                 for key in table])
    return {q["id"]: (q["correct"], samples) for q in questions}, table


def compare_draws(folder, threshold):
    """Count the first correct answer in each half after summarize_samples verifies IDs and grading."""
    counts = defaultdict(lambda: [0, 0])
    for line in (folder / "completions.jsonl").read_text().splitlines():
        item = json.loads(line)
        counts[item["id"]][item["sample"] // 8] += int(item["correct"])
    with (folder / "draw-comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["train_id", "correct_first_8", "correct_second_8", "new_in_second_8"])
        for train_id, (first, second) in sorted(counts.items()):
            writer.writerow([train_id, first, second, int(first == 0 and second > 0)])
    first = sum(a > 0 for a, b in counts.values())
    combined = sum(a + b > 0 for a, b in counts.values())
    result = {"questions": len(counts), "first_8": first,
              "second_8": sum(b > 0 for a, b in counts.values()), "all_16": combined,
              "new_questions": combined - first, "threshold": threshold,
              "run_g16": combined - first >= threshold}
    write_json(folder / "draw-comparison.json", result)
    return result


def read_pass_counts(path):
    with path.open(newline="") as stream:
        return {row["id"]: (int(row["correct"]), int(row["samples"])) for row in csv.DictReader(stream)}


def predict_options(script):
    """Options a saved group_model.py accepts, with their literal choices (None when not restricted here)."""
    tree = ast.parse(script.read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    options = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                and node.args and isinstance(node.args[0], ast.Constant)):
            choices = next((k.value for k in node.keywords if k.arg == "choices"), None)
            if isinstance(choices, ast.Name):
                choices = constants.get(choices.id)  # An imported name stays unchecked.
            elif choices is not None:
                choices = ast.literal_eval(choices)
            options[node.args[0].value] = choices
    return options


def supports(script, needed):
    if not script.is_file():
        return False
    options = predict_options(script)
    return all(flag in options and (value is None or options[flag] is None or value in options[flag])
               for flag, value in needed.items())


def bf16_supported():
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def execute(cmd, config, logs):
    command = [str(x) for x in cmd]
    with (config / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    with (logs / "console.log").open("a", buffering=1) as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)




def trace_sft_examples(train_rows, groups_path, arm, seed, arithmetic=True):
    """Keep one original, structurally connected self-sample per eligible course question.

    T39 also recomputed each written equation in Python (`arithmetic=True`, Level 3). T60 replays the same
    selection with `arithmetic=False`, so only the connected surface structure and the supplied answer decide.
    """
    if arm not in ("targeted", "uniform"):
        raise ValueError("Choose targeted or uniform SFT")
    from group_recipes import first_operation
    held = set(holdout_ids(train_rows))
    rows = {r["id"]: r for r in train_rows if r["id"] not in held}
    targets = {}
    def rank(key, namespace):
        return sha256(f"{seed}|{namespace}|{key}".encode()).digest()

    def working(row, text):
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
        # Some valid add–multiply traces keep the leading addend on both sides.
        # Normalize only for inspection. The SFT target always retains the original text.
        if first and " + " in expression and " * " in expression:
            addend = expression.split(" + ")[0]
            prefix = expression + " = " + addend + " + "
            if segments[0].startswith(prefix) and segments[0][len(prefix):].isdigit():
                segments[0] = first + " = " + segments[0][len(prefix):]
        equations = []
        for line in segments[:-1]:
            match = re.fullmatch(r"\s*\(?\s*(-?\d+)\s*([*+-])\s*(-?\d+)\s*\)?\s*=\s*(-?\d+)\s*", line.replace("×","*").replace("−","-"))
            if not match:
                return False
            left, op, right, result = match.groups()
            # Check the model's written training equations before accepting its own trace.
            # No answers or targets are generated, and this check is never used during inference.
            a, b = int(left), int(right)
            if arithmetic and {"*": a*b, "+": a+b, "-": a-b}[op] != int(result):
                return False
            equations.append((left, op, right, result))
        left, op, right, middle = equations[0]
        target = first or expression
        if f"{left} {op} {right}" != target and not (op in "+*" and f"{right} {op} {left}" == target):
            return False
        if not first:
            return int(middle) == final
        a,op2,b,end = equations[1]
        remaining = expression.replace("(" + first + ")", middle).replace(first, middle)
        if f"{a} {op2} {b}" != remaining and not (op2 in "+*" and f"{b} {op2} {a}" == remaining):
            return False
        return int(end) == final

    with groups_path.open() as stream:
        for line in stream:
            group = json.loads(line)
            i = group["train_id"]
            if i not in rows:
                raise ValueError(f"Rollout outside the training pool: {i}")
            row = rows[i]
            for draw in group["draws"]:
                text = draw["completion"]
                if (draw["base"] != 1.0 or int(draw["prediction"]) != int(row["answer"])
                        or not working(row, text)):
                    continue
                if i not in targets or rank(text, "trace") < rank(targets[i], "trace"):
                    targets[i] = text
    order = sorted(targets, key=lambda i: rank(i,"question"))
    hard = {i for i in order if template_of(rows[i]["expression"]) == TEMPLATES[-1]}
    if len(hard) < 160 or len(order) < 480 or len(order)-len(hard) < 320:
        raise ValueError(f"Insufficient distinct questions ({len(order)} eligible, {len(hard)} hard)")
    chosen = (order[:480] if arm == "uniform"
              else [i for i in order if i in hard][:160] + [i for i in order if i not in hard][:320])
    chosen.sort(key=lambda i: rank(i,"question"))
    examples = [{"id": i, "expression": rows[i]["expression"], "completion": targets[i]} for i in chosen]
    return examples, {"arm": arm, "eligible_rows": len(order), "eligible_multiply_subtract": len(hard),
                      "unique_rows": len(chosen), "by_shape": dict(Counter(template_of(rows[i]["expression"]) for i in chosen)),
                      "cap_per_question": 1, "overlap_with_holdout": len(set(chosen) & held)}



def format_tools(module):
    """Helper files a format task's collection worker imports. Fill-in formats share the `fill_in.py` engine."""
    return ("clean_trace_filter.py", *(("fill_in.py",) if module.startswith("fill_in_") else ()),
            *(f"{base}.py" for base in FORMAT_BASES.get(module, ())), f"{module}.py")


def multiply_subtract_schedule(train_rows, steps=200, seed=42):
    """Build a deterministic 8-prompt/step GRPO schedule that puts 6 slots on DD * DD - DD and 2 on the other templates.

    The 300 multiply-subtract questions are shuffled anew on each pass, so 200 updates visit each of them four times;
    the other templates' questions come from one shuffled order of all 1,500, so no other question repeats.
    """
    by_id = {row["id"]: row for row in train_rows}
    if len(by_id) != 1800:
        raise ValueError(f"Expected 1,800 supplied training rows, got {len(by_id)}")
    ms_ids = sorted(tid for tid, row in by_id.items() if template_of(row["expression"]) == "DD * DD - DD")
    other_ids = sorted(tid for tid, row in by_id.items() if template_of(row["expression"]) != "DD * DD - DD")
    if steps * 6 % len(ms_ids) or steps * 2 > len(other_ids):
        raise ValueError(f"{steps} updates do not cover the multiply-subtract questions in whole passes")
    rng = random.Random(seed)
    ms_order = []
    for _ in range(steps * 6 // len(ms_ids)):
        ms_order += rng.sample(ms_ids, len(ms_ids))
    other_order = rng.sample(other_ids, steps * 2)
    schedule = []
    for step in range(steps):
        batch = ms_order[6 * step:6 * step + 6] + other_order[2 * step:2 * step + 2]
        rng.shuffle(batch)
        schedule.append(batch)
    meta = {"multiply_subtract": len(ms_ids), "multiply_subtract_passes": steps * 6 // len(ms_ids),
            "other_questions": steps * 2, "slots_per_update": {"multiply_subtract": 6, "other": 2}, "updates": steps}
    return meta, schedule


def script_trace_schedule(train_rows, steps=240, seed=42, slots=None):
    """Build a deterministic 8-prompt/step GRPO schedule for the script-trace tasks (T131 to T134).

    `slots` gives the questions per update by template, "other" standing for the templates it does not name; the
    default is T131's: 5 `DD * DD - DD` questions (all 300, shuffled anew on each of four passes over 240 updates), 1
    `DD * D`, 1 `(DD - DD) * D` and 1 of the three other templates. Every slot but multiply-subtract comes from one
    shuffled order of its own questions, so none of those repeats.
    """
    slots = dict(SCRIPT_SCHEDULE_SLOTS["T131"] if slots is None else slots)
    if (not slots or list(slots)[0] != "DD * DD - DD" or sum(slots.values()) != 8
            or any(type(n) is not int or n < 1 for n in slots.values())
            or set(slots) - {*TEMPLATES, "other"} or (set(TEMPLATES) - set(slots) and "other" not in slots)):
        raise ValueError(f"Script-trace slots must start with DD * DD - DD, cover every template (or name `other`) "
                         f"and fill 8 questions with positive counts: {slots}")
    by_id = {row["id"]: row for row in train_rows}
    if len(by_id) != 1800:
        raise ValueError(f"Expected 1,800 supplied training rows, got {len(by_id)}")
    pools = {key: [] for key in slots}
    for tid in sorted(by_id):
        shape = template_of(by_id[tid]["expression"])
        pools[shape if shape in pools else "other"].append(tid)
    hard, per_hard = pools["DD * DD - DD"], slots["DD * DD - DD"]
    if steps * per_hard % len(hard) or any(steps * n > len(pools[k]) for k, n in slots.items() if k != "DD * DD - DD"):
        raise ValueError(f"{steps} updates do not fit the script-trace schedule {slots}")
    rng = random.Random(seed)
    orders = {"DD * DD - DD": [x for _ in range(steps * per_hard // len(hard)) for x in rng.sample(hard, len(hard))]}
    for key, n in list(slots.items())[1:]:
        orders[key] = rng.sample(pools[key], steps * n)
    schedule = []
    for step in range(steps):
        batch = [x for key, n in slots.items() for x in orders[key][n * step:n * step + n]]
        rng.shuffle(batch)
        schedule.append(batch)
    meta = {"slots_per_update": slots, "updates": steps, "multiply_subtract_passes": steps * per_hard // len(hard),
            "distinct_questions": len({x for batch in schedule for x in batch})}
    return meta, schedule


def focused_replay_schedule(train_rows, groups_path, steps=100, seed=42):
    """Build a deterministic 8-prompt/step GRPO continuation schedule from parent training-only logs.

    Each update draws 8 distinct supplied training IDs:
      - 4 from DD * DD - DD questions with any wrong draw in the parent run (pass-2 misses prioritized)
      - 2 from the remaining DD * DD - DD questions (broad multiply-subtract anchor)
      - 1 from non-(DD * DD - DD) questions with any wrong draw in the parent run
      - 1 from the remaining non-(DD * DD - DD) questions (broad easy/medium replay)
    """
    by_id = {row["id"]: row for row in train_rows}
    if len(by_id) != 1800:
        raise ValueError(f"Expected 1,800 supplied training rows, got {len(by_id)}")
    groups = [json.loads(line) for line in Path(groups_path).read_text().splitlines() if line.strip()]
    if len(groups) < 1800:
        raise ValueError(f"Expected at least 1,800 parent training groups in {groups_path}")
    any_err = set()
    pass2_err = set()
    pass2_start = len(groups) - 1800
    for idx, group in enumerate(groups):
        tid = group["train_id"]
        if tid not in by_id:
            raise ValueError(f"Non-training ID {tid} in parent log")
        total_draws = len(group["draws"]) if isinstance(group["draws"], list) else int(group["draws"])
        if group["correct"] < total_draws:
            any_err.add(tid)
            if idx >= pass2_start:
                pass2_err.add(tid)
    ms_ids = sorted(tid for tid, row in by_id.items() if template_of(row["expression"]) == "DD * DD - DD")
    other_ids = sorted(tid for tid, row in by_id.items() if template_of(row["expression"]) != "DD * DD - DD")
    ms_focus = [tid for tid in ms_ids if tid in any_err]
    ms_anchor = [tid for tid in ms_ids if tid not in any_err]
    other_focus = [tid for tid in other_ids if tid in any_err]
    other_anchor = [tid for tid in other_ids if tid not in any_err]
    if len(ms_focus) < 4 or len(ms_anchor) < 2 or len(other_focus) < 1 or len(other_anchor) < 1:
        raise ValueError("Parent training log lacks enough focus or anchor questions for a focused replay")

    rng = random.Random(seed)

    def cycle_stream(pool, prioritize=()):
        pri = [item for item in pool if item in prioritize]
        rest = [item for item in pool if item not in prioritize]
        while True:
            p_shuf = list(pri)
            r_shuf = list(rest)
            rng.shuffle(p_shuf)
            rng.shuffle(r_shuf)
            for item in p_shuf + r_shuf:
                yield item

    def take_unique(gen, count, taken):
        picked = []
        while len(picked) < count:
            cand = next(gen)
            if cand not in taken:
                taken.add(cand)
                picked.append(cand)
        return picked

    s_ms_f = cycle_stream(ms_focus, pass2_err)
    s_ms_a = cycle_stream(ms_anchor)
    s_ot_f = cycle_stream(other_focus, pass2_err)
    s_ot_a = cycle_stream(other_anchor)

    schedule = []
    for _ in range(steps):
        taken = set()
        batch = (
            take_unique(s_ms_f, 4, taken)
            + take_unique(s_ms_a, 2, taken)
            + take_unique(s_ot_f, 1, taken)
            + take_unique(s_ot_a, 1, taken)
        )
        rng.shuffle(batch)
        schedule.append(batch)
    meta = {
        "ms_focus": len(ms_focus),
        "ms_focus_pass2": sum(item in pass2_err for item in ms_focus),
        "ms_anchor": len(ms_anchor),
        "other_focus": len(other_focus),
        "other_focus_pass2": sum(item in pass2_err for item in other_focus),
        "other_anchor": len(other_anchor),
        "slots_per_update": {"ms_focus": 4, "ms_anchor": 2, "other_focus": 1, "other_anchor": 1},
        "updates": steps,
    }
    return meta, schedule


def run_task(group, task, kit, seed=42, source_id="", control_ids=(), *,
             expected_parent=None, change="", parameters=None, notebook_feature="", snapshot_steps=(), sft_only=False):
    if task in ("T62", "T63", "T64", "T66", "T67", "T68", "T69", "T70", "T71", "T72", "T73", "T74", "T75", "T76", "T77", "T78", "T79", "T80", "T81", "T82", "T83", "T84", "T85", "T86", "T87", "T88", "T89", "T90", "T91", "T92", "T93", "T94", "T95", "T96", "T97", "T98", "T99", "T100", "T101", "T102", "T103", "T104", "T105", "T106", "T107", "T108", "T109", "T110", "T111", "T112", "T113", "T114"):
        raise ValueError(f"Use the dedicated {task} notebook for this experiment")
    if task == "T59":
        raise ValueError("Use the dedicated T59 matched SFT notebook")
    if task == "T58":
        raise ValueError("Use the dedicated T58 notebook for matched chained-equation training")
    if task == "T57":
        raise ValueError("Use the dedicated T57 notebook for matched expression schedules and product credit")
    if task == "T56":
        raise ValueError("Use the dedicated T56 notebook for syntax-masked SFT and strict trace GRPO")
    if task == "T53":
        raise ValueError("Use the dedicated T53 notebook for reward feedback at token branches")
    if task == "T52":
        raise ValueError("Use the dedicated T52 notebook for rank-expanded GRPO")
    if task == "T51":
        raise ValueError("Use the dedicated T51 notebook for mixed-question GRPO")
    if task == "T50":
        raise ValueError("Use the dedicated T50 notebook for formatting-only GRPO")
    if task in ("Q18", "Q19", "Q20", "Q21", "Q22", "Q23", "Q24"):
        raise ValueError(f"Use the dedicated {task} frozen prompt comparison notebook")
    if task == "Q16":
        raise ValueError("Use the dedicated Q16 compact prompt evaluation notebook")
    if task == "Q15":
        raise ValueError("Run the dedicated Q15 training-only verbal prompt comparison notebook")
    if task == "Q14":
        raise ValueError("Run the dedicated Q14 notebook for the frozen verbal prompt check")
    if task == "T49":
        raise ValueError("Use the dedicated T49 notebook for final-label-filtered trace collection and holdout selection")
    if task == "T48":
        raise ValueError("Use the dedicated T48 notebook to share one SFT checkpoint across both reward arms")
    if task == "Q13":
        raise ValueError("Run the dedicated Q13 notebook for frozen T40 training-only sampling")
    if task in ("Q12", "T43", "T44", "T46"):
        raise ValueError(f"Run the dedicated {task} notebook for its same-device holdout protocol")
    if task not in GROUPS[group]:
        raise ValueError(f"{task} is outside group {group}. Choose from {GROUPS[group]}")
    if snapshot_steps and (task != "T03" or sorted(set(snapshot_steps)) != list(snapshot_steps)
                           or any(type(n) != int or not 0 < n < recipe(task, parameters).steps for n in snapshot_steps)):
        raise ValueError("Snapshot steps must be unique, increasing intermediate T03 updates")
    arms = {**MAIN_REWARD_ARMS, "T30": ("exact", "order", "provided-label"), "T31": ("prefix-four",), "T32": ("units-digit",)}
    if task in arms and change and change not in arms[task]:
        raise ValueError(f"Invalid reward arm for {task}: {change}")
    if task in MAIN_REWARD_ARMS and (seed != 42 or parameters):
        raise ValueError("T21 reward comparisons use the registered seed and fixed settings")
    if task == "T29" and change not in ("mistakes", "uniform"):
        raise ValueError("Choose the mistakes or uniform arm of T29")
    root = drive_results()
    selected = source_run(root, source_id) if source_id else None
    if task in SOURCE_REQUIRED and selected is None:
        raise ValueError(f"{task} needs an exact source run ID from Drive")
    if selected and task not in RUN_EVALUATIONS and task not in SOURCES:
        raise ValueError(f"{task} must start from the frozen base")
    if selected and task in SOURCES and selected["task"] not in SOURCES[task]:
        raise ValueError(f"{task} reads a saved {' or '.join(SOURCES[task])} run, not {selected['task']}")
    if task == "T39" and (selected["status"] != "complete" or selected.get("reward_arm") != "provided-label"
                          or change not in ("uniform", "targeted") or seed != 42 or parameters):
        raise ValueError("T39 needs completed T36 provided-label rollouts and a registered seed-42 SFT arm")
    if task == "T60" and (selected["status"] != "complete" or selected.get("reward_arm") != "provided-label"
                          or seed != 42 or parameters):
        raise ValueError("T60 replays T39 on the completed T36 provided-label run with seed 42")
    if task == "T61" and (selected is None or selected["status"] != "complete" or seed != 42 or parameters):
        raise ValueError("T61 builds its corpus from a completed T60 run with seed 42")
    if task in SCRIPT_TRACE_TASKS and (selected is not None or type(seed) is not int
                                       or seed not in (42, *SCRIPT_TRACE_SEEDS)
                                       or any(change.endswith(f"seed{n}") != (seed == n) for n in SCRIPT_TRACE_SEEDS)
                                       or set(parameters or {}) - set(FRESH_TRACE_OVERRIDES)):
        # A fresh LoRA on the frozen base; another seed must be named, and only FRESH_TRACE_OVERRIDES may be overridden.
        raise ValueError(f"{task} starts from the frozen base with seed 42, or a seed in {SCRIPT_TRACE_SEEDS} under a "
                         f"CHANGE ending in seed<n>; only {', '.join(FRESH_TRACE_OVERRIDES)} may be overridden")
    if sft_only and (task not in SFT_SCREEN_TASKS or control_ids or set(parameters or {}) - {"sft_epochs"}):
        raise ValueError(f"Only {', '.join(SFT_SCREEN_TASKS)} are screened by their SFT alone, without controls or "
                         f"GRPO parameters")
    if task == "T130" and clean_root_lineage(root, source_id) is None:
        raise ValueError("T130 starts from a T121 rebuilt from T36 through a T60 that did not read Q11's archive")
    if task in SEED_PAIRED_TASKS and (selected is None or selected["status"] != "complete" or type(seed) is not int
                                      or seed not in (42, 43) or (seed == 43) != change.endswith("seed43")
                                      or set(parameters or {}) - set(FRESH_TRACE_OVERRIDES if task in FRESH_FROM_SOURCE else ())):
        # The recipe is fixed except for FRESH_TRACE_OVERRIDES of a fresh-LoRA trace task; seed 43 must be named.
        raise ValueError(f"{task} starts from a completed {SOURCES[task][0]} run with seed 42, or seed 43 under a "
                         "CHANGE ending in seed43" + (f"; only {', '.join(FRESH_TRACE_OVERRIDES)} may be overridden"
                                                      if task in FRESH_FROM_SOURCE else ""))
    followups = ("Q11", "T40", "T41", "T42")
    if task in followups:
        from partial_product_traces import UNIFORM, TARGETED, HARD, verified, mixed_schedule
        arm = "uniform" if source_id == UNIFORM else "targeted"
        if source_id not in (UNIFORM, TARGETED) or selected["status"] != "complete":
            raise ValueError("Select an original completed T39 arm")
        if task != "T41" and (source_id != UNIFORM or seed != 42 or parameters):
            raise ValueError("This comparison requires the T39 uniform control and seed 42")
        if task == "T41":
            lr = (parameters or {}).get("lr", 3e-5)
            if seed not in (42, 43) or lr not in (1e-5, 3e-5) or set(parameters or {}) - {"lr"}:
                raise ValueError("T41 compares two learning rates and two paired seeds")
            if change != f"{arm}-{'low' if lr == 1e-5 else 'ref'}{seed}":
                raise ValueError("T41 suffix must identify the starting adapter, rate and rollout seed")
    parent_task = preceding_task(task, selected["task"] if selected else None)
    if expected_parent is not None and expected_parent != parent_task:
        raise ValueError(f"Notebook declares from{expected_parent}, but this run requires from{parent_task}")
    kind = "evaluation" if task.startswith("Q") or (task == "T18" and selected) else "training"
    default_change = DESCRIPTIONS[task] + ("-rescore" if task == "T18" and selected else "")
    if kind == "evaluation" and parameters:
        allowed = EVALUATION_PARAMETERS.get(task, ())
        if not isinstance(parameters, dict) or set(parameters) - set(allowed):
            raise ValueError("Evaluation uses the saved adapter's settings")
        if parameters.get("prompt", "starter") not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt template {parameters['prompt']!r}")
    if parameters and not notebook_feature and (not change or change == default_change):
        raise ValueError("Set a distinct CHANGE suffix for parameter variations under this task")
    if kind == "training" and seed != 42 and not change:
        change = f"seed{seed}"
    settings = recipe(task, parameters) if task in CHANGES else None
    if kind == "training" and selected and selected.get("prompt") == CONDITIONAL_PROMPT:
        if settings.prompt != CONDITIONAL_PROMPT or selected.get("prompt_text") != CONDITIONAL_MULTIPLICATION:
            raise ValueError("Continuation must use the exact conditional multiplication prompt saved by its parent")
    if task in DATA_SOURCES:
        if selected["task"] == DATA_SOURCES[task] and selected["status"] != "complete":
            raise ValueError(f"Source run {selected['run_id']} has not completed")
        if selected["prompt"] != settings.prompt:
            raise ValueError(f"{task} uses the {settings.prompt} prompt; {selected['run_id']} used {selected['prompt']}")
    controls = [source_run(root, name) for name in dict.fromkeys(control_ids)]
    for control in controls:
        if control["task"] not in controls_for(task) or control["status"] != "complete" or control.get("sft_only"):
            raise ValueError(f"Invalid comparison for {task}: {control['run_id']}")
        original = root / "evaluations" / "validation" / control["run_id"] / "predictions.csv"
        audit_predictions(kit, "validation", original)
        if task == "T18":
            final_adapter(root, control)
    input_adapter = None
    owner = None
    if task in ("T41", "T42", *SFT_CONTINUATIONS):
        owner, input_adapter = sft_owner(root, selected)
    elif (selected and task not in FRESH_FROM_SOURCE and task in (*WARM_STARTS, *SFT_EVALUATIONS.values())
          and selected["task"] in WARM_STARTS):
        owner, input_adapter = sft_owner(root, selected)
        if task in WARM_STARTS:
            if parameters and "sft_epochs" in parameters:
                raise ValueError("The saved supervised adapter fixes the SFT epochs")
            saved = source_run(root, owner)["settings"]
            if (settings.rank, settings.mlp_rank, settings.alpha, list(settings.targets)) != (
                    saved["rank"], saved.get("mlp_rank"), saved["alpha"], list(saved["targets"])):
                raise ValueError("Use the saved supervised adapter's rank, alpha and target projections")
    elif task in ("Q08", "Q09", *STEP_TASKS):
        owner, input_adapter = sft_owner(root, selected)
        if selected["status"] != "complete" or source_run(root, owner)["sft_settings"]["epochs"] != 2:
            raise ValueError(f"{task} requires a completed two-epoch T03 supervised adapter")
    elif task == "Q10":
        if (selected["status"] != "complete" or selected.get("reward_arm") != "provided-label"
                or selected["selected_checkpoint"]["checkpoint"] != "step-0325"):
            raise ValueError("Q10 requires the holdout-selected T36 provided-label step 325")
        input_adapter = checked_adapter(root, source_id, "grpo/step-0325")
        digest = sha256((input_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        if digest != "3357f4f78e74423d96cce71311c2d887cddb2c5b42e87f828666c0aec1fc1266":
            raise ValueError("Unexpected T36 adapter checksum at step 325")
    elif selected and task in (*RUN_EVALUATIONS, "Q07", "T18", *FOCUSED_REPLAY_TASKS, *FORMAT_TASKS, *FORMAT_PROBES):
        input_adapter = final_adapter(root, selected)  # Format tasks and probes sample their collection with it.

    if task == "T29" and (selected["status"] != "complete" or source_run(root, owner)["sft_settings"]["epochs"] != 2):
        raise ValueError("T29 must start from a completed two-epoch T03 supervised adapter")
    if owner and kind == "training" and settings.prompt == CONDITIONAL_PROMPT and task != "T29":
        if source_run(root, owner).get("prompt_text") != CONDITIONAL_MULTIPLICATION:
            raise ValueError("GRPO requires an SFT checkpoint trained with this exact prompt")
    started = datetime.now(ZoneInfo("America/New_York"))
    cfg = allocate_run(root / "configs", GROUP_NAMES[group], task, parent_task, change, started,
                       notebook_feature=notebook_feature)
    name = cfg.name
    logs = root / "logs" / name
    logs.mkdir(parents=True)
    trained = root / "checkpoints" / name
    val = root / "evaluations" / "validation" / name
    test = root / "evaluations" / "test" / name
    held = root / "evaluations" / "holdout" / name
    sampled = root / "evaluations" / "train" / name
    if settings:
        prompt, tokens = settings.prompt, settings.greedy_tokens
    elif task == "Q07":
        prompt, tokens = "one_intermediate", 64
    elif selected:
        prompt, tokens = selected.get("prompt", "starter"), selected.get("greedy_max_new_tokens", 64)
    else:
        prompt, tokens = {"Q00": ("starter", 64), "Q03": ("starter", 128), "Q05": (None, 128),
                          "Q04": ((parameters or {}).get("prompt", "starter"), None)}[task]
    train_rows = read_rows(kit / "train.csv")
    holdout = holdout_ids(train_rows)
    include_holdout = settings is not None and settings.pool in FULL_MAIN_POOLS
    outside = training_pool(train_rows, settings.prompt if settings else None, include_holdout=include_holdout)
    recorded = None
    if task == "T18" and selected:
        recorded = selected.get("settings")
    elif settings:
        # Record the update count the worker will run; two-stage tasks split it across stages.
        recorded = asdict(fit_to_pool(settings, len(outside)) if settings.pool != "all" else settings)
        if not recorded["warmup_steps"]:  # Listed only when a recipe warms up (T133), as earlier records were written.
            del recorded["warmup_steps"]
    record = {"schema": 1, "run_id": name, "kind": kind, "group": group, "task": task,
              "started_at": started.isoformat(), "from_task": parent_task,
              # A probe samples its collection with this run's own seed.
              "seed": selected["seed"] if selected and kind == "evaluation" and task not in FORMAT_PROBES else seed,
              "source_run": source_id or None, "controls": list(dict.fromkeys(control_ids)),
              "control_seeds": {c["run_id"]: c.get("seed") for c in controls},
              "pending_control_tasks": [t for t in controls_for(task) if t not in {c["task"] for c in controls}],
              "notebook_feature": notebook_feature, "change": change, "parameter_overrides": parameters or {},
              "settings": recorded, "status": "running",
              "prompt": prompt, "greedy_max_new_tokens": tokens}
    if sft_only:  # Marked from the start, so a screen that fails or stops is never read as a full run.
        record["sft_only"] = True
    if prompt == CONDITIONAL_PROMPT:
        record["prompt_text"] = CONDITIONAL_MULTIPLICATION
    if task in (*WARM_STARTS, *SFT_EVALUATIONS.values()):
        record["sft_run"] = owner or name
    if task in WARM_STARTS:
        record["sft_settings"] = dict(SFT_SETTINGS[task])
        if task in RECIPE_SFT_EPOCHS:
            record["sft_settings"]["epochs"] = settings.sft_epochs
        if task == "T03":
            record["sft_settings"].update(updates=225 * settings.sft_epochs)
            if owner:
                record["sft_settings"] = source_run(root, owner)["sft_settings"]
    if task == "T29":
        record.update(sft_run=name, initial_sft_run=owner, sft_arm=change)
    if snapshot_steps:
        record["snapshot_steps"] = list(snapshot_steps)
    if settings and settings.pool in TWO_STAGE_POOLS:
        record["stage_steps"] = stage_steps(settings, len(outside))
    if task == "Q08":
        record.update(sft_run=owner, sampling={"samples": 16, "temperature": 0.9, "top_p": 1.0,
                      "max_new_tokens": 64, "template": "DD + D * D", "minimum_new_questions": 30})
    if task in MAIN_REWARD_ARMS:
        record.update(reward_arm=change or default_change, recipe_reference_run="12-04-01-47_G_research-main-line-T21-fromT20-one-step")
    if task == "Q09" or task in STEP_TASKS:
        prompt = "one_step_per_line"
        record.update(prompt=prompt, sft_run=owner, greedy_max_new_tokens=64)
        ids, provided = step_pool(train_rows, seed, pilot=task == "Q09")
        write_json(cfg / "training-ids.json", sorted(ids))
        record["reward_arm"] = change or default_change
    if task == "Q04":
        record["sampling"] = {"samples": 16, "temperature": 1.0, "top_p": 1.0, "max_new_tokens": 128}
    uses_holdout = task in ("Q05", "Q06", "Q10") or (settings is not None
                                              and settings.pool in ("outside_holdout", "difficulty_filter",
                                                                    "self_difficulty_filter"))
    if task in ("T41", "T42", *SFT_CONTINUATIONS):
        record.update(sft_run=owner, initial_sft_run=owner, reward_arm="reference", prompt_order_seed=42)
        record["sft_adapter_file_sha256"] = sha256((input_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if uses_holdout:
        record["holdout"] = {"file": "holdout.json", "seed": HOLDOUT_SEED,
                             "per_template": HOLDOUT_PER_TEMPLATE, "size": len(holdout)}

    def worker(stage, *args, code=cfg):
        drive_results()
        execute([sys.executable, "-B", "-u", code / "group_model.py", stage, "--kit", kit, *args], cfg, logs)

    def evaluate(path, split, adapter, template, source=None, tokens=64, dtype=None, trace_limit=25, penalty=None):
        code = root / "configs" / source["run_id"] if source else cfg
        path.parent.mkdir(parents=True, exist_ok=True)
        if (source and source.get("legacy") and template == "starter" and tokens == 64 and dtype is None
                and split != "holdout"):
            drive_results()
            script = code / "baseline.py"
            execute([sys.executable, "-B", "-u", script, "predict", "--data",
                     kit / f"{split}.csv", "--output", path, "--adapter", adapter], cfg, logs)
        else:
            needed = {"--split": split, "--prompt": template, "--adapter": None}
            needed.update({"--max-new-tokens": None} if tokens != 64 else {})
            needed.update({"--dtype": dtype} if dtype else {})
            needed.update({"--repetition-penalty": None} if penalty is not None else {})
            if not supports(code / "group_model.py", needed):
                # A legacy run or an older team worker without this split, prompt, length or dtype: use this
                # run's verified worker, whose default decoding is the same greedy call.
                code = cfg
            script = code / "group_model.py"
            args = ["--output", path, "--split", split, "--prompt", template]
            if tokens != 64:
                args += ["--max-new-tokens", tokens]
            if dtype:
                args += ["--dtype", dtype]
            if penalty is not None:
                args += ["--repetition-penalty", penalty]
            if adapter:
                args += ["--adapter", adapter]
            worker("predict", *args, code=code)
        record.setdefault("predict_scripts", {})[str(path.relative_to(root))] = str(script.relative_to(root))
        metrics = audit_predictions(kit, split, path)
        write_json(path.with_suffix(".metrics.json"), metrics)
        if split == "holdout":
            print(accuracy_line(f"Holdout {path.parent.name}", metrics), flush=True)
        else:
            print(f"{path}\n{json.dumps(metrics, indent=2)}", flush=True)
            if split == "validation":
                error_traces(kit, split, path, limit=trace_limit)
        return metrics

    def training(stage, target, adapter=None, label=None, pool=None, sft_data=None, steps=None):
        args = ["--task", task, "--seed", seed, "--output", target, "--logs", logs / (label or stage)]
        if task in STEP_TASKS or task in MAIN_REWARD_ARMS:
            args += ["--step-arm", change or default_change]
        if task in REFERENCE_REWARD_TASKS and stage == "grpo":
            args += ["--step-arm", "reference"]
        if snapshot_steps and stage == "grpo":
            args += ["--snapshot-steps", *snapshot_steps]
        if parameters:
            args += ["--parameters", json.dumps(parameters, sort_keys=True)]
        if pool is not None:
            args += ["--pool", pool]
        if steps is not None:
            args += ["--stage-steps", steps]
        if sft_data is not None:
            args += ["--sft-data", sft_data]
        if adapter:
            args += ["--adapter", adapter]
        worker(stage, *args)

    def sampling(folder, samples, template, adapter=None, ids=None, *, tokens=128, temperature=1.0, split="train",
                 sample_seed=None):
        args = ["--output", folder, "--seed", seed if sample_seed is None else sample_seed, "--samples", samples,
                "--prompt", template, "--max-new-tokens", tokens, "--temperature", temperature]
        if split != "train":
            args += ["--sample-split", split]
        if ids is not None:
            args += ["--pool", write_ids(f"sample-{folder.name}", ids)]
        if adapter:
            args += ["--adapter", adapter]
        worker("sample", *args)
        return summarize_samples(kit, folder, samples, ids, split)

    def write_ids(label, ids):
        path = cfg / f"{label}.json"
        write_json(path, sorted(ids))
        return path

    def stage_summary(label, pool, planned):
        stats = logs / label / "stats.json"
        values = json.loads(stats.read_text()) if stats.is_file() else {}
        return {"stage": label, "pool": pool, "planned_steps": planned, "steps": values.get("steps"),
                "prompt_groups": values.get("prompt_groups"),
                "mixed_reward_groups": values.get("mixed_reward_groups"),
                "mixed_reward_fraction": values.get("mixed_reward_fraction"),
                "groups_with_correct_answer": values.get("groups_with_correct_answer")}

    def select_checkpoint(stage_dirs):
        scores = []
        for stage_dir in stage_dirs:
            for checkpoint in sorted(stage_dir.glob("step-*")):
                metrics = evaluate(held / stage_dir.name / checkpoint.name / "predictions.csv", "holdout",
                                   checkpoint, settings.prompt, tokens=settings.greedy_tokens)
                scores.append({"stage": stage_dir.name, "checkpoint": checkpoint.name, "path": str(checkpoint),
                               **{level: metrics[level]["accuracy"] for level in ("all", "easy", "medium", "hard")},
                               "correct": metrics["all"]["correct"], "invalid": metrics["all"]["invalid"]})
        if not scores:
            raise RuntimeError("No saved checkpoints to choose from")
        chosen = scores[max(range(len(scores)), key=lambda i: (scores[i]["correct"], i))]
        copytree(chosen["path"], trained / "adapter")
        # The worker saves the tokenizer once per stage; the final adapter carries it like the original tasks.
        copytree(Path(chosen["path"]).parent / "tokenizer", trained / "adapter", dirs_exist_ok=True)
        write_json(held / "selection.json", {"rule": "highest holdout accuracy; ties go to the later checkpoint",
                                             "selected": chosen, "checkpoints": scores})
        print_table("Holdout accuracy by checkpoint (300 training questions never used for updates)",
                    ["stage", "checkpoint", "all", "easy", "medium", "hard", "invalid"],
                    [[s["stage"], s["checkpoint"] + (" *" if s is chosen else ""),
                      *(f"{s[level]:.1%}" for level in ("all", "easy", "medium", "hard")), s["invalid"]]
                     for s in scores])
        return chosen

    def main_line(start_adapter):
        if settings.pool in ("full_difficulty_filter", "self_difficulty_filter"):
            stages = []
            warm_steps, focus_steps = record["stage_steps"]
            stage1_dir = trained / "grpo-stage1"
            scope = "full training pool" if settings.pool == "full_difficulty_filter" else "non-holdout pool"
            print(f"Stage 1 (warm-up on {scope}): {warm_steps} updates over {len(outside)} questions", flush=True)
            training("grpo", stage1_dir, start_adapter, label="grpo-stage1", steps=warm_steps,
                     pool=write_ids("pool-stage1", outside))
            stages.append(stage_summary("grpo-stage1", {"questions": len(outside), "pool": len(outside)}, warm_steps))
            previous = stage1_dir / f"step-{warm_steps:04d}" if settings.save_every else stage1_dir
            counts, _ = sampling(sampled / "stage2", 8, settings.prompt, adapter=previous, ids=outside,
                                 tokens=settings.training_tokens, temperature=settings.temperature)
            pool, sizes = difficulty_pool({key: counts[key] for key in outside}, f"{seed}-stage2")
            print(f"Stage 2 (focused): {focus_steps} updates over the pool {json.dumps(sizes)}", flush=True)
            stage2_target = trained / "grpo-stage2" if settings.save_every else trained / "adapter"
            training("grpo", stage2_target, previous, label="grpo-stage2", steps=focus_steps,
                     pool=write_ids("pool-stage2", pool))
            stages.append(stage_summary("grpo-stage2", sizes, focus_steps))
            record["stages"] = stages
            if settings.save_every:
                record["selected_checkpoint"] = select_checkpoint([stage1_dir, stage2_target])
            return
        if settings.pool == "difficulty_filter":
            counts = read_pass_counts(root / "evaluations" / "train" / selected["run_id"] / "pass-rates.csv")
            stages, previous = [], None
            for number in (1, 2):
                label = f"grpo-stage{number}"
                if number == 2:
                    # Re-estimate pass rates with the adapter that finished stage 1.
                    counts, _ = sampling(sampled / "stage2", 8, settings.prompt, adapter=previous, ids=outside,
                                         tokens=settings.training_tokens, temperature=settings.temperature)
                pool, sizes = difficulty_pool({key: counts[key] for key in outside}, f"{seed}-stage{number}")
                steps = record["stage_steps"][number - 1]
                print(f"Stage {number}: {steps} updates over the pool {json.dumps(sizes)}", flush=True)
                training("grpo", trained / label, previous, label=label, steps=steps,
                         pool=write_ids(f"pool-stage{number}", pool))
                stages.append(stage_summary(label, sizes, steps))
                previous = trained / label / f"step-{steps:04d}"
            stage_dirs = [trained / "grpo-stage1", trained / "grpo-stage2"]
        else:
            pool_label = "pool-full-train" if settings.pool in FULL_MAIN_POOLS else "pool-outside-holdout"
            training("grpo", trained / "grpo", start_adapter, pool=write_ids(pool_label, outside))
            stages = [stage_summary("grpo", {"pool": len(outside)}, record["settings"]["steps"])]
            stage_dirs = [trained / "grpo"]
        record["stages"] = stages
        if settings.pool in FULL_MAIN_POOLS:
            final_step = f"step-{record['settings']['steps']:04d}"
            final_dir = stage_dirs[-1] / final_step
            for _ in range(10):
                if ((final_dir / "adapter_config.json").is_file()
                        and (final_dir / "adapter_model.safetensors").is_file()
                        and (stage_dirs[-1] / "tokenizer").is_dir()):
                    break
                time.sleep(2)
            if not (final_dir / "adapter_model.safetensors").is_file():
                raise RuntimeError(f"Expected final full-pool checkpoint at {final_dir}")
            copytree(final_dir, trained / "adapter")
            copytree(stage_dirs[-1] / "tokenizer", trained / "adapter", dirs_exist_ok=True)
            record["selected_checkpoint"] = {"stage": stage_dirs[-1].name, "checkpoint": final_step,
                                             "path": str(final_dir),
                                             "rule": "final annealed checkpoint (full 1,800 train pool; no holdout)"}
        else:
            record["selected_checkpoint"] = select_checkpoint(stage_dirs)

    def rft_data():
        course = runpy.run_path(str(kit / "reward.py"))
        source = root / "evaluations" / "train" / selected["run_id"] / "completions.jsonl"
        completions = [json.loads(line) for line in source.read_text().splitlines()]
        # Excluded: the holdout and, under few-shot prompts, the example rows themselves.
        excluded = {row["id"] for row in train_rows} - set(outside)
        sft_cfg = SFT_SETTINGS[task]
        balanced = bool(sft_cfg.get("balance_templates", False))
        prefer_steps = bool(sft_cfg.get("prefer_steps", True))
        examples, table = rft_examples(train_rows, completions, excluded, course["parse_answer"],
                                       course["INVALID"], prefer_steps=prefer_steps,
                                       balance_templates=balanced, seed=seed)
        if not examples:
            raise ValueError(f"{selected['run_id']} has no finished, label-matching completions")
        path = cfg / "rft-sft-data.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in examples))
        record["rft_data"] = {"file": path.name, "source_run": selected["run_id"], "examples": len(examples),
                              "questions": sum(row["with_example"] for row in table.values()),
                              "prefer_steps": prefer_steps, "balance_templates": balanced, "templates": table}
        label = ("Self-sampled SFT set (step-preserving, 1:1 template-balanced)" if balanced
                 else "Self-sampled SFT set (step-preserving, up to two correct completions per question)")
        print_table(label, ["template", "questions", "with_example", "examples"],
                    [[t, *table[t].values()] for t in table])
        return path

    def dtype_check():
        reference = "bf16" if bf16_supported() else "fp32"
        results = {}
        for dtype in (reference, "fp16"):
            results[dtype] = evaluate(val / f"dtype-{dtype}" / "predictions.csv", "validation", input_adapter,
                                      prompt, selected, tokens=tokens, dtype=dtype, trace_limit=5)
        change = paired(kit, val / f"dtype-{reference}" / "predictions.csv", val / "dtype-fp16" / "predictions.csv")
        degrades = results["fp16"]["all"]["correct"] < results[reference]["all"]["correct"]
        check = {"reference": reference, "fp16_degrades": degrades,
                 "inference_dtype_without_bf16": "fp32" if degrades else "fp16",
                 "validation": {d: {k: m["all"][k] for k in ("accuracy", "correct", "invalid")}
                                for d, m in results.items()},
                 "fp16_versus_reference": {k: change[k] for k in ("corrected", "newly_missed", "mcnemar_p_value")}}
        write_json(test / "dtype-check.json", check)
        record["dtype_check"] = check
        print(f"Validation under {reference} and fp16: {json.dumps(check['validation'])}. Without bf16, run "
              f"inference in {check['inference_dtype_without_bf16']}.", flush=True)
        return "fp32" if reference == "fp32" and degrades else None

    def sample_adapter(folder, adapter):
        """Q32's measure of one adapter: each validation question sampled Q32_SAMPLES times at temperature 1.0 with
        the fixed sampling seed. The mean pass rate and its standard error over the questions."""
        counts, table = sampling(folder, Q32_SAMPLES, prompt, adapter, tokens=tokens, temperature=1.0,
                                 split="validation", sample_seed=Q32_SEED)
        rates = [correct / total for correct, total in counts.values()]
        mean = sum(rates) / len(rates)
        spread = (sum((r - mean) ** 2 for r in rates) / (len(rates) - 1)) ** 0.5
        result = {"adapter": str(adapter.relative_to(root)),
                  "adapter_sha256": sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
                  "pass_rate": mean, "standard_error": spread / len(rates) ** 0.5,
                  "all_correct": table["all"]["pass_rate_1"], "below_half": sum(r < 0.5 for r in rates),
                  "invalid": table["all"]["invalid"], "finished": table["all"]["finished"],
                  "templates": {k: v["pass@1"] for k, v in table.items() if k != "all"}}
        print(f"{folder.name}: validation pass rate {mean:.4f} +/- {result['standard_error']:.4f} "
              f"({table['all']['pass_rate_1']} of {len(rates)} questions right in all {Q32_SAMPLES} samples)",
              flush=True)
        return result

    def sampling_record(adapters, **extra):
        try:  # The sampling worker loads the course's dtype: bf16 where supported, otherwise fp16.
            import torch
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            precision = None if gpu is None else "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        except ImportError:
            gpu = precision = None
        result = {"samples": Q32_SAMPLES, "temperature": 1.0, "repetition_penalty": 1.0, "sampling_seed": Q32_SEED,
                  "max_new_tokens": tokens, "prompt": prompt, "gpu": gpu, "precision": precision, "adapters": adapters,
                  **extra}
        write_json(val / "sampled-validation.json", result)
        return result

    def sampled_validation():
        """Q32 (node 9): every saved adapter of the source run, in training order, deduplicated by content."""
        folder = root / "checkpoints" / source_id
        candidates = [("sft", "sft-adapter")] + [
            (f"grpo-{path.name}", f"grpo/{path.name}") for path in sorted((folder / "grpo").glob("step-*"))
        ] + [("final", "adapter")]
        summary, labels = {}, {}
        for label, subfolder in candidates:
            if not (folder / subfolder / "adapter_model.safetensors").is_file():
                continue
            adapter = checked_adapter(root, source_id, subfolder)
            digest = sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
            if digest in labels:  # The final adapter is a copy of the last GRPO checkpoint.
                summary[label] = {"same_as": labels[digest], "adapter_sha256": digest}
                continue
            labels[digest] = label
            summary[label] = sample_adapter(val / "sampled" / label, adapter)
        return sampling_record(summary)

    def checkpoint_average():
        """Q34 (node 11): the source run's GRPO checkpoints after the middle of training, averaged element-wise into
        one adapter of the same size (an average along one training run, not across runs), then scored greedily on
        validation and by Q32's sampling."""
        steps = (selected.get("settings") or {}).get("steps")
        if not steps:
            raise ValueError(f"{source_id} records no GRPO step count")
        folder = root / "checkpoints" / source_id / "grpo"
        chosen = [path for path in sorted(folder.glob("step-*")) if int(path.name.split("-")[1]) > steps / 2]
        if len(chosen) < 2:
            raise ValueError(f"{source_id} has fewer than two GRPO checkpoints after step {steps // 2}")
        for path in chosen:
            checked_adapter(root, source_id, f"grpo/{path.name}")
        averaged = trained / "averaged"
        average_adapters(chosen, averaged, root)
        greedy = evaluate(val / "averaged" / "predictions.csv", "validation", averaged, prompt, tokens=tokens)
        result = sampling_record({"averaged": sample_adapter(val / "sampled" / "averaged", averaged)},
                                 checkpoints=[path.name for path in chosen], greedy=greedy["all"])
        return result

    write_json(cfg / "run.json", record)
    print(f"Run {name}", flush=True)
    try:
        extra_tools = (("clean_trace_filter.py",) if task == "T47"
                       else format_tools(FORMAT_TASKS[task]) if task in FORMAT_TASKS
                       else format_tools(FORMAT_TASKS[FORMAT_PROBES[task]]) if task in FORMAT_PROBES
                       else ("clean_trace_filter.py", "fill_in.py", "verify_probe.py") if task == "Q30"
                       else ("clean_trace_filter.py", "clean_lineage.py")
                       if task in ("T60", "T61", "T130")
                       else ("partial_product_traces.py",) if task in (*followups, "T45")
                       else ("script_traces.py",) if task in SCRIPT_TRACE_TASKS else ())
        for file in (*TOOLS, *extra_tools):
            copyfile(Path(__file__).parent / file, cfg / file)
        for file in COURSE_CODE:
            copyfile(kit / file, cfg / file)
        if uses_holdout:
            write_json(cfg / "holdout.json", {"seed": HOLDOUT_SEED, "per_template": HOLDOUT_PER_TEMPLATE,
                                              "ids": holdout})
        predictions = val / "predictions.csv"
        if task == "Q01":
            dtype = dtype_check()
            predictions = test / f"{name}_submission.csv"
            evaluate(predictions, "test", input_adapter, prompt, selected, tokens=tokens, dtype=dtype)
            record.update(export_dtype=dtype or "auto",
                          inference_dtype_without_bf16=record["dtype_check"]["inference_dtype_without_bf16"])
        elif task == "Q25":
            # The submission's decoder on all 1,800 training questions, to locate the remaining greedy errors.
            # Without bf16, decode in fp32 as the T65 export recorded (fp16 changed a validation answer there).
            dtype = None if bf16_supported() else "fp32"
            predictions = sampled / "predictions.csv"
            evaluate(predictions, "train", input_adapter, prompt, selected, tokens=tokens, dtype=dtype)
            error_traces(kit, "train", predictions, limit=0)
            record.update(inference_dtype="bf16" if dtype is None else dtype)
        elif task == "Q29":
            # The same adapter, decoder and dtype with the repetition penalty at 1.0 and at Qwen's default 1.1, on
            # validation and on all 1,800 training questions: a paired measurement of that one decoding setting.
            dtype = None if bf16_supported() else "fp32"
            comparison = {}
            for penalty in (1.0, 1.1):
                for split, folder in (("validation", val), ("train", sampled)):
                    path = folder / f"penalty-{penalty}" / "predictions.csv"
                    evaluate(path, split, input_adapter, prompt, selected, tokens=tokens, dtype=dtype, penalty=penalty)
                    error_traces(kit, split, path, limit=0)
                    comparison[f"{split}@{penalty}"] = json.loads(path.with_suffix(".metrics.json").read_text())["all"]
            for split, folder in (("validation", val), ("train", sampled)):
                effect = paired(kit, folder / "penalty-1.1" / "predictions.csv",
                                folder / "penalty-1.0" / "predictions.csv", split=split)
                write_json(folder / "penalty-1.0-vs-1.1.json", effect)
                comparison[f"{split} 1.0 vs 1.1"] = {k: effect[k] for k in ("corrected", "newly_missed", "mcnemar_p_value")}
            record.update(inference_dtype="bf16" if dtype is None else dtype, repetition_penalty=comparison)
            predictions = val / "penalty-1.0" / "predictions.csv"
        elif task == "Q31":
            # The same adapter, prompt, token limit and penalty decoded in fp32 and in fp16 on validation, each paired
            # with the source run's saved validation predictions (its bf16 or fp16 export): does the score hold?
            source_predictions = root / "evaluations/validation" / source_id / "predictions.csv"
            checks = {}
            for dtype in ("fp32", "fp16"):
                path = val / dtype / "predictions.csv"
                evaluate(path, "validation", input_adapter, prompt, selected, tokens=tokens, dtype=dtype)
                effect = paired(kit, source_predictions, path)
                write_json(val / dtype / "versus-saved.json", effect)
                metrics = json.loads(path.with_suffix(".metrics.json").read_text())["all"]
                checks[dtype] = {"correct": metrics["correct"], "invalid": metrics["invalid"],
                                 **{k: effect[k] for k in ("corrected", "newly_missed", "corrected_ids", "newly_missed_ids")}}
            saved = json.loads(source_predictions.with_suffix(".metrics.json").read_text())["all"]["correct"]
            record.update(dtype_check={"saved": saved, **checks})
            predictions = val / "fp32" / "predictions.csv"
        elif task == "Q32":
            record["sampled_validation"] = sampled_validation()
            predictions = None
        elif task == "Q34":
            record["checkpoint_average"] = checkpoint_average()
            predictions = val / "averaged" / "predictions.csv"
        elif task == "Q30":
            # Measurement only: does a check the model writes (R + c, against its own minuend) flag its wrong answers?
            execute([sys.executable, "-B", "-u", cfg / "verify_probe.py", "probe", "--kit", kit, "--output", sampled,
                     "--adapter", input_adapter], cfg, logs)
            record["verify_probe"] = json.loads((sampled / "verify-probe.json").read_text())
            predictions = None
        elif task in FORMAT_PROBES:
            # Collection only: how often the source model fills the new format in correctly, before any training.
            module = FORMAT_TASKS[FORMAT_PROBES[task]]
            parent_corpus = import_module(module).parent_corpus(root, source_id)
            record.update(probed_format=FORMAT_PROBES[task], parent_adapter_file_sha256=sha256(
                (input_adapter / "adapter_model.safetensors").read_bytes()).hexdigest())
            write_json(cfg / "run.json", record)
            drive_results()
            execute([sys.executable, "-B", "-u", cfg / f"{module}.py", "collect", "--kit", kit, "--output", sampled,
                     "--adapter", input_adapter, "--parent-corpus", parent_corpus, "--seed", seed], cfg, logs)
            record["collection"] = json.loads((sampled / "coverage.json").read_text())
            predictions = None
        elif task == "Q11":
            from partial_product_traces import collect
            initial = collect(root, kit, sampled)
            record["coverage"] = (initial if initial["training_gate_passed"] else
                                  collect(root, kit, sampled / "remaining", previous=sampled))
            if not record["coverage"]["training_gate_passed"]:
                record["coverage"] = collect(root, kit, sampled / "units-first", previous=sampled / "remaining")
            predictions = None
        elif task == "Q10":
            scores = {}
            prompts = ("one_step_per_line", "split_multiplication")
            for template in prompts:
                path = held / template / "predictions.csv"
                scores[template] = evaluate(path, "holdout", input_adapter, template, selected,
                                            tokens=128, dtype="bf16", trace_limit=5)
            baseline, candidate = (held / template / "predictions.csv" for template in prompts)
            historical = root / "evaluations/holdout" / source_id / "grpo/step-0325/predictions.csv"
            repeat = paired(kit, historical, baseline, "holdout")
            effect = paired(kit, baseline, candidate, "holdout")
            question_shape = {r["id"]: template_of(r["expression"]) for r in split_rows(kit, "holdout")}
            effect["by_shape"] = {
                shape: {key: sum(question_shape[i] == shape for i in effect[key + "_ids"])
                        for key in ("corrected", "newly_missed")} for shape in TEMPLATES}
            branch = "prompt-only-grpo" if scores[prompts[1]]["all"]["correct"] > scores[prompts[0]]["all"]["correct"] else "targeted-and-uniform-sft"
            decision = {"checkpoint": "grpo/step-0325", "adapter_sha256": digest, "scores": scores,
                        "historical_repeat": repeat, "paired": effect, "branch": branch,
                        "rule": "Higher overall greedy exact match on the same 300 holdout IDs; a tie selects SFT."}
            write_json(held / "prompt-comparison.json", decision)
            record.update(prompt_check=decision, greedy_max_new_tokens=128)
            predictions = None
        elif task == "Q07":
            evaluate(predictions, "validation", input_adapter, prompt, tokens=tokens)
            reference = root / "evaluations" / "validation" / selected["run_id"] / "predictions.csv"
            write_json(val / "prompt-effect.json", paired(kit, reference, predictions))
        elif task in ("Q00", "Q03"):
            print("Frozen base: 0 trainable parameters", flush=True)
            evaluate(predictions, "validation", None, "starter", tokens=tokens)
            if task == "Q03":
                record["failures"] = failure_report(kit, predictions, val)
        elif task == "Q09":
            sampling(sampled, 8, prompt, input_adapter, sorted(ids), tokens=64, temperature=0.9)
            groups = defaultdict(list)
            for line in (sampled / "completions.jsonl").read_text().splitlines():
                sample = json.loads(line)
                groups[sample["id"]].append(sample["completion"])
            reports = {}
            for arm in ("exact", "order", "provided-label", "units-digit"):
                totals = Counter()
                for row in train_rows:
                    if row["id"] not in groups:
                        continue
                    scores, evidence = shaped_group(STEP_ARMS[arm], row["expression"], int(row["answer"]),
                                                    groups[row["id"]], provided)
                    draws = evidence["draws"]
                    totals.update(groups=1, mixed=len(set(scores)) > 1,
                                  additional_mixed=len(set(scores)) > 1 and len({d["base"] for d in draws}) == 1,
                                  qualifying_wrong=sum(d["order"] and d["base"] == 0.1 for d in draws),
                                  order=sum(d["order"] for d in draws), provided=sum(d["provided_value"] for d in draws))
                reports[arm] = dict(totals)
            record["pilot"] = reports
            print(json.dumps(reports, indent=2), flush=True)
            evaluate(predictions, "validation", input_adapter, prompt, tokens=64)
        elif task == "Q08":
            spec = record["sampling"]
            ids = [row["id"] for row in train_rows if template_of(row["expression"]) == spec["template"]]
            if len(set(ids)) != 300 or len(ids) != 300 or prompt != "starter" or seed != selected["seed"]:
                raise ValueError("Q08 requires 300 unique target questions and the original prompt and seed")
            sampling(sampled, spec["samples"], prompt, input_adapter, ids,
                     tokens=spec["max_new_tokens"], temperature=spec["temperature"])
            record["draw_comparison"] = compare_draws(sampled, spec["minimum_new_questions"])
            print(json.dumps(record["draw_comparison"]), flush=True)
            predictions = None
        elif task == "Q04":
            print("Frozen base: 0 trainable parameters", flush=True)
            _, table = sampling(sampled, 16, prompt)
            record.update(pass_rates=str(sampled / "pass-rates.csv"), pass_at_k=table)
            predictions = None
        elif task == "Q05":
            print("Frozen base: 0 trainable parameters", flush=True)
            results = []
            for template in Q05_PROMPTS:
                hold = evaluate(held / template / "predictions.csv", "holdout", None, template, tokens=tokens)
                check = evaluate(val / "templates" / template / "predictions.csv", "validation", None, template,
                                 tokens=tokens, trace_limit=5)
                results.append({"template": template, "holdout": hold["all"]["accuracy"],
                                "holdout_correct": hold["all"]["correct"], "validation": check["all"]["accuracy"],
                                **{level: check[level]["accuracy"] for level in ("easy", "medium", "hard")},
                                "validation_invalid": check["all"]["invalid"]})
            # Choose on the holdout; ties go to the earlier, simpler template. Validation only confirms.
            best = max(range(len(results)), key=lambda i: (results[i]["holdout_correct"], -i))
            chosen = results[best]["template"]
            for suffix in (".csv", ".jsonl", ".metrics.json", ".errors.json", ".errors.jsonl"):
                src = val / "templates" / chosen / f"predictions{suffix}"
                if src.is_file():
                    copyfile(src, val / f"predictions{suffix}")
            record.update(prompt=chosen, best_template=chosen, templates=results)
            write_json(val / "prompt-selection.json", {"rule": "highest holdout accuracy; ties go to the earlier "
                                                               "template", "chosen": chosen, "templates": results})
            print_table("Frozen base at 128 tokens by prompt template (validation: easy / medium / hard)",
                        ["template", "holdout", "validation", "easy", "medium", "hard", "invalid"],
                        [[r["template"] + (" *" if r["template"] == chosen else ""),
                          *(f"{r[k]:.1%}" for k in ("holdout", "validation", "easy", "medium", "hard")),
                          r["validation_invalid"]] for r in results])
        elif task in SFT_EVALUATIONS.values():
            source = source_run(root, owner)
            evaluate(predictions, "validation", input_adapter, prompt, source, tokens=tokens)
            if task == "Q06":
                metrics = evaluate(held / "predictions.csv", "holdout", input_adapter, prompt, source, tokens=tokens)
                record["holdout_accuracy"] = metrics["all"]["accuracy"]
        elif selected and task == "T18":
            evaluate(predictions, "validation", input_adapter, "without_example", selected)
        else:
            if WARM_STARTS.get(task) == "trace_sft":
                if task in FORMAT_TASKS:
                    formatter = import_module(FORMAT_TASKS[task])
                    parent_corpus = formatter.parent_corpus(root, source_id)
                    record["parent_adapter_file_sha256"] = sha256(
                        (input_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
                    write_json(cfg / "run.json", record)
                    drive_results()
                    execute([sys.executable, "-B", "-u", cfg / f"{FORMAT_TASKS[task]}.py", "collect", "--kit", kit,
                             "--output", sampled, "--adapter", input_adapter, "--parent-corpus", parent_corpus,
                             "--seed", seed], cfg, logs)
                    record["collection"] = json.loads((sampled / "coverage.json").read_text())
                    if not record["collection"]["gate_passed"]:
                        raise RuntimeError(f"{task} collection gate not met: {json.dumps(record['collection']['by_template'])}")
                    examples, corpus = formatter.load_examples(train_rows, sampled / formatter.CORPUS_FILE)
                    corpus["source_file"] = str(sampled / formatter.CORPUS_FILE)
                    print_table(formatter.CORPUS_TITLE, ["template", "examples"],
                                [[t, corpus["by_template"][t]] for t in TEMPLATES])
                elif task in SCRIPT_TRACE_TASKS:
                    from script_traces import build_examples
                    examples, corpus = build_examples(train_rows, SCRIPT_TRACE_TASKS[task])
                    print_table(f"Script-written SFT corpus ({corpus['format']})", ["template", "examples"],
                                [[t, corpus["by_template"][t]] for t in TEMPLATES])
                elif task == "T39":
                    examples, corpus = trace_sft_examples(train_rows, root / "logs" / source_id / "grpo/groups.jsonl",
                                                          change, seed)
                elif task == "T60":
                    from clean_lineage import (FRESH_PARTIALS, PARTIALS_FILE, T36_RUN, hard_rows, replay_partials,
                                               t36_groups, t60_corpus, teacher)
                    selection, audit = trace_sft_examples(train_rows, t36_groups(root), "uniform", seed,
                                                          arithmetic=False)
                    hard = hard_rows(train_rows, selection)
                    fresh = change == FRESH_PARTIALS  # T130's root: Q11's archive is not read.
                    partials, draws = replay_partials(root, hard, q11=not fresh)
                    missing = sorted(set(hard) - set(partials))
                    record["collection"] = ({"hard_questions": len(hard), "q11_archive_read": False,
                                             "covered_by_t36_rollouts": len(partials), "to_collect": missing} if fresh
                                            else {"hard_questions": len(hard), "q11_draws": draws,
                                                  "q11_covered": len(partials), "to_collect": missing})
                    if missing:
                        sampled.mkdir(parents=True, exist_ok=True)
                        write_json(sampled / "ids.json", missing)
                        write_json(cfg / "run.json", record)
                        drive_results()
                        execute([sys.executable, "-B", "-u", cfg / "clean_lineage.py", "collect", "--kit", kit,
                                 "--adapter", teacher(root), "--ids", sampled / "ids.json", "--output", sampled],
                                cfg, logs)
                        record["collection"]["new_draws"] = json.loads((sampled / "coverage.json").read_text())
                        collected = json.loads((sampled / PARTIALS_FILE).read_text())
                        partials.update({key: collected[key] for key in missing if key in collected})
                    write_json(cfg / "run.json", record)
                    examples = t60_corpus(train_rows, selection, partials)
                    corpus = {"rollouts": T36_RUN, "selection": audit, "arithmetic_check": False,
                              "partial_products": len(set(hard) & set(partials)),
                              "dropped_without_partial_product": sorted(set(hard) - set(partials)),
                              "examples": len(examples),
                              "by_template": {t: sum(template_of(e["expression"]) == t for e in examples)
                                              for t in TEMPLATES}}
                    print_table("T60 SFT corpus (T39 uniform selection without its arithmetic check; "
                                + ("partial products collected anew with T36" if fresh else "Q11 partial products")
                                + "; final answer and surface structure only; dropped: "
                                f"{corpus['dropped_without_partial_product']})", ["template", "examples"],
                                [[t, corpus["by_template"][t]] for t in TEMPLATES])
                elif task == "T61":
                    from clean_lineage import TOP_UP_DRAWS, t61_corpus, top_up, uncovered
                    from clean_trace_filter import load_and_verify_clean_corpus
                    built = t61_corpus(root, train_rows, source_id, seed)
                    missing = uncovered(train_rows, built)
                    record["top_up"] = {"questions": len(missing), "draws_per_question": TOP_UP_DRAWS,
                                        "adapter": source_id}
                    if missing:
                        write_json(cfg / "run.json", record)
                        sampling(sampled / "top-up", TOP_UP_DRAWS, settings.prompt, final_adapter(root, selected),
                                 missing, tokens=settings.training_tokens, temperature=settings.temperature)
                        built = top_up(train_rows, built, sampled / "top-up" / "completions.jsonl",
                                       f"{name}/top-up", seed)
                        added = sorted(set(missing).difference(uncovered(train_rows, built)))
                        split_of = {key: "holdout" if key in holdout else "dev" for key in added}
                        record["top_up"].update(added=len(added), added_by_template_and_split=dict(Counter(
                            f"{template_of(r['expression'])} · {split_of[r['id']]}"
                            for r in train_rows if r["id"] in split_of)))
                    source_corpus = cfg / "t61-corpus.jsonl"
                    source_corpus.write_text("".join(json.dumps(item, ensure_ascii=True) + "\n" for item in built))
                    examples, corpus = load_and_verify_clean_corpus(source_corpus, train_rows)
                    corpus["source_file"] = str(source_corpus)
                    print_table("T61 clean-lineage SFT corpus (T47's rule over T60 and T35 outputs only)",
                                ["template", "examples"], [[t, corpus["by_template"][t]] for t in TEMPLATES])
                elif task == "T47":
                    from clean_trace_filter import (T40_RUN, T47_CORPUS_FILENAME, T47_CORPUS_SHA256,
                                                    build_clean_full1800_partials, load_and_verify_clean_corpus)
                    candidates = [
                        root / "manifests" / T47_CORPUS_FILENAME,
                        Path("/content/project2-group-tools") / T47_CORPUS_FILENAME,
                        Path(__file__).resolve().parents[2] / "result/manifests" / T47_CORPUS_FILENAME,
                    ]
                    source_corpus = next((p for p in candidates if p.is_file()), None)
                    if source_corpus is None:
                        if not (root / "logs" / T40_RUN / "grpo/groups.jsonl").is_file():
                            raise FileNotFoundError(
                                f"Place {T47_CORPUS_FILENAME} (SHA-256 {T47_CORPUS_SHA256}) in "
                                f"{root / 'manifests'} or supply archived runs under {root}"
                            )
                        rebuilt = build_clean_full1800_partials(root, train_rows, seed=42)
                        source_corpus = cfg / T47_CORPUS_FILENAME
                        source_corpus.write_text("".join(json.dumps(item, ensure_ascii=True) + "\n" for item in rebuilt))
                    examples, corpus = load_and_verify_clean_corpus(
                        source_corpus, train_rows, expected_sha256=T47_CORPUS_SHA256
                    )
                    corpus["source_file"] = str(source_corpus)
                    print_table("T47 clean final-answer-only SFT corpus (full 1,800 train.csv pool; zero intermediate arithmetic)",
                                ["template", "examples"],
                                [[t, corpus["by_template"][t]] for t in TEMPLATES])
                elif task == "T45":
                    from partial_product_traces import (T40_RUN, T45_CORPUS_FILENAME, T45_CORPUS_SHA256,
                                                        build_expanded_partials, load_and_verify_expanded_partials)
                    candidates = [
                        root / "manifests" / T45_CORPUS_FILENAME,
                        Path("/content/project2-group-tools") / T45_CORPUS_FILENAME,
                        Path(__file__).resolve().parents[2] / "result/manifests" / T45_CORPUS_FILENAME,
                    ]
                    source_corpus = next((p for p in candidates if p.is_file()), None)
                    if source_corpus is None:
                        if not (root / "logs" / T40_RUN / "grpo/groups.jsonl").is_file():
                            raise FileNotFoundError(
                                f"Place {T45_CORPUS_FILENAME} (SHA-256 {T45_CORPUS_SHA256}) in "
                                f"{root / 'manifests'} or supply archived T40/T39 logs under {root}"
                            )
                        rebuilt = build_expanded_partials(root, train_rows, seed=42)
                        source_corpus = cfg / T45_CORPUS_FILENAME
                        source_corpus.write_text("".join(json.dumps(item, ensure_ascii=True) + "\n" for item in rebuilt))
                    examples, corpus = load_and_verify_expanded_partials(
                        source_corpus, train_rows, expected_sha256=T45_CORPUS_SHA256
                    )
                    corpus["source_file"] = str(source_corpus)
                    print_table("T45 verified expanded partial-product SFT corpus (dev split only)",
                                ["template", "examples"],
                                [[t, corpus["by_template"][t]] for t in TEMPLATES])
                else:
                    evidence = root / "evaluations/train/12-04-12-30_C_sft-grpo-Q11-fromT39-partials"
                    for phase in ("units-first", "remaining"):
                        if (evidence / phase / "coverage.json").is_file():
                            evidence = evidence / phase
                            break
                    report = json.loads((evidence / "coverage.json").read_text())
                    examples = [json.loads(line) for line in (root / "configs" / UNIFORM / "sft-examples.jsonl").read_text().splitlines()]
                    replacements = json.loads((evidence / "verified.json").read_text())
                    rows = {r["id"]: r for r in train_rows if r["id"] in outside}
                    expected = {e["id"] for e in examples if HARD.fullmatch(e["expression"])}
                    if (not report["training_gate_passed"] or len(examples) != 480 or len(expected) != 67
                            or expected != set(replacements) or len({e["id"] for e in examples}) != 480):
                        raise ValueError("The complete matched set needs verified traces for all 67 IDs")
                    for e in examples:
                        if e["id"] in replacements:
                            text = replacements[e["id"]]
                            if not verified(rows[e["id"]], text):
                                raise ValueError(f"Unverified partial product for {e['id']}")
                            e["completion"] = text
                    corpus = {"control": UNIFORM, "coverage_path": str(evidence.relative_to(root)), "changed_targets": 67,
                              "identical_targets": 413, "identical_question_order": True}
                path = cfg / "sft-examples.jsonl"
                path.write_text("".join(json.dumps(example) + "\n" for example in examples))
                record.update(sft_corpus=corpus, reward_arm="reference")
                write_json(cfg / "run.json", record)
                input_adapter = trained / "sft-adapter"
                training("sft", input_adapter, sft_data=path)
                before = val / "sft/predictions.csv"
                sft_metrics = evaluate(before, "validation", input_adapter, prompt, tokens=settings.greedy_tokens)
                if task in FORMAT_TASKS:
                    formatter = import_module(FORMAT_TASKS[task])
                    record["format_adoption"] = {"sft": formatter.adoption(split_rows(kit, "validation"),
                                                                       before.with_suffix(".jsonl"))}
                    write_json(cfg / "run.json", record)
                    if sft_metrics["all"]["correct"] < formatter.SFT_GATE:
                        raise RuntimeError(f"{task} SFT-only scored {sft_metrics['all']['correct']}/300, below the "
                                           f"pre-registered {formatter.SFT_GATE} needed for GRPO")
                    problem = branch_gate_problem(task, formatter, record["format_adoption"]["sft"])
                    if problem:
                        raise RuntimeError(problem)
                if task in SCRIPT_TRACE_TASKS:
                    import script_traces
                    adoption = script_traces.adoption(split_rows(kit, "validation"), before.with_suffix(".jsonl"),
                                                      SCRIPT_TRACE_TASKS[task])
                    adoption["truncated"] = sum(not json.loads(line)["finished"] for line in
                                                before.with_suffix(".jsonl").read_text().splitlines())
                    record["format_adoption"] = {"sft": adoption}
                    write_json(cfg / "run.json", record)
                    if sft_only:  # Node 11's screen: the SFT adapter's Q32 sampling, then stop before GRPO.
                        record.update(sampled_validation=sampling_record(
                            {"sft": sample_adapter(val / "sampled" / "sft", input_adapter)}),
                                      status="complete", predictions=str(before))
                        if before.with_suffix(".errors.json").is_file():
                            record["error_traces"] = str(before.with_suffix(".errors.json"))
                        return record
                    branches = adoption.get("branches", {})
                    if (sft_metrics["all"]["correct"] < script_traces.SFT_GATE
                            or adoption["hard_in_shape"] < script_traces.SHAPE_GATE or adoption["truncated"]
                            or any(b["in_shape"] < script_traces.BRANCH_GATE * b["rows"] for b in branches.values())):
                        raise RuntimeError(f"{task} SFT gate not met: SFT-only {sft_metrics['all']['correct']}/300 "
                                           f"(needs {script_traces.SFT_GATE}), multiply-subtract in shape "
                                           f"{adoption['hard_in_shape']}/{adoption['hard_rows']} (needs "
                                           f"{script_traces.SHAPE_GATE}), truncated {adoption['truncated']} (needs 0)"
                                           + "".join(f", {name} branch in shape {b['in_shape']}/{b['rows']} (needs "
                                                     f"{script_traces.BRANCH_GATE:.0%})" for name, b in branches.items()))
                if settings.pool not in FULL_MAIN_POOLS:
                    evaluate(held / "sft/predictions.csv", "holdout", input_adapter, prompt, tokens=settings.greedy_tokens)
            elif task in WARM_STARTS:
                if task == "T29":
                    baseline = sampled / "initial" / "predictions.csv"
                    evaluate(baseline, "train", input_adapter, prompt, tokens=64)
                    predictions_by_id = {r["id"]: int(r["answer"]) for r in read_rows(baseline)}
                    selection = continuation_examples(train_rows, predictions_by_id, change, seed)
                    selection_path = cfg / "sft-training-ids.json"
                    write_json(selection_path, selection)
                    output = trained / "sft-adapter"
                    training("sft", output, input_adapter, sft_data=selection_path)
                    input_adapter = output
                elif not input_adapter:
                    input_adapter = trained / "sft-adapter"
                    training("sft", input_adapter, sft_data=rft_data() if WARM_STARTS[task] == "rft_sft" else None)
                intermediate = run_task(group, SFT_EVALUATIONS[task], kit, seed=seed, source_id=name,
                                        notebook_feature=notebook_feature, change=change)
                record["sft_evaluation_run"] = intermediate["run_id"]
                before = Path(intermediate["predictions"])
                write_json(cfg / "run.json", record)
            if task == "T42":
                eligible = [r for r in train_rows if r["id"] in outside]
                ids, schedule = mixed_schedule(eligible, root / "logs" / UNIFORM / "grpo/groups.jsonl", seed)
                write_json(cfg / "mixed-training-ids.json", ids)
                write_json(cfg / "prompt-schedule.json", schedule)
                record["sampling_design"] = {"mixed_ids": len(ids), "reserved_per_update": 2,
                                             "source": UNIFORM, "updates": len(schedule)}
                write_json(cfg / "run.json", record)
            if task in FOCUSED_REPLAY_TASKS:
                parent_groups = root / "logs" / source_id / "grpo/groups.jsonl"
                meta, schedule = focused_replay_schedule(train_rows, parent_groups, settings.steps, seed)
                write_json(cfg / "prompt-schedule.json", schedule)
                record["reward_arm"] = "reference"
                record["parent_adapter_file_sha256"] = sha256((input_adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
                record["sampling_design"] = {"source": source_id, **meta}
                write_json(cfg / "run.json", record)
            if task in SCRIPT_TRACE_TASKS:
                meta, schedule = script_trace_schedule(train_rows, settings.steps, seed, SCRIPT_SCHEDULE_SLOTS[task])
                write_json(cfg / "prompt-schedule.json", schedule)
                record["sampling_design"] = meta
                write_json(cfg / "run.json", record)
            if task in MULTIPLY_SUBTRACT_FOCUS_TASKS:
                meta, schedule = multiply_subtract_schedule(train_rows, settings.steps, seed)
                write_json(cfg / "prompt-schedule.json", schedule)
                record["sampling_design"] = meta
                write_json(cfg / "run.json", record)
            if settings.pool == "all":
                training("grpo", trained / "adapter", input_adapter)
            else:
                main_line(input_adapter)
            metrics = evaluate(predictions, "validation", trained / "adapter", settings.prompt,
                               tokens=settings.greedy_tokens)
            if task in FORMAT_TASKS:
                record["format_adoption"]["final"] = import_module(FORMAT_TASKS[task]).adoption(
                    split_rows(kit, "validation"), predictions.with_suffix(".jsonl"))
            if task in SCRIPT_TRACE_TASKS:
                final = import_module("script_traces").adoption(split_rows(kit, "validation"),
                                                                predictions.with_suffix(".jsonl"), SCRIPT_TRACE_TASKS[task])
                final["truncated"] = sum(not json.loads(line)["finished"] for line in
                                         predictions.with_suffix(".jsonl").read_text().splitlines())
                record["format_adoption"]["final"] = final
            for step in snapshot_steps:
                evaluate(val / f"step-{step:04d}" / "predictions.csv", "validation",
                         trained / "snapshots" / f"step-{step:04d}", settings.prompt, tokens=settings.greedy_tokens)
            if task in WARM_STARTS:
                write_json(val / f"compared-to-{SFT_EVALUATIONS.get(task, 'sft')}.json", paired(kit, before, predictions))
            if task in SFT_CONTINUATIONS:  # The source run's SFT-only predictions from the same adapter.
                write_json(val / "compared-to-sft.json",
                           paired(kit, root / "evaluations/validation" / owner / "sft/predictions.csv", predictions))
            print(accuracy_line(f"{task} validation", metrics), flush=True)
            print(f"Trainable LoRA parameters: {settings.trainable_count:,}", flush=True)

        for control in controls:
            parent = control["run_id"]
            comparison_dir = val / "controls" / parent
            original = root / "evaluations" / "validation" / parent / "predictions.csv"
            if task == "T18":
                alternate = comparison_dir / "without-example.csv"
                evaluate(alternate, "validation", final_adapter(root, control), "without_example", control)
                write_json(comparison_dir / "prompt-effect.json", paired(kit, original, alternate))
                original = alternate
            effect = paired(kit, original, predictions)
            write_json(comparison_dir / ("decoding-effect.json" if task == "Q03" else "training-effect.json"), effect)
            print(f"Versus {parent}: corrected {effect['corrected']}, newly missed {effect['newly_missed']}, "
                  f"exact McNemar p = {effect['mcnemar_p_value']:.4g}", flush=True)
            if task == "Q03":
                failure_report(kit, original, comparison_dir)
        record.update(status="complete", predictions=str(predictions) if predictions else None)
        if predictions and predictions.with_suffix(".errors.json").is_file():
            record["error_traces"] = str(predictions.with_suffix(".errors.json"))
    except BaseException as exc:
        record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(cfg / "run.json", record)
    return record
