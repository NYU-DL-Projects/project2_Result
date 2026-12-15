"""Colab setup, Drive run lineage and checked exports for the Project 2 notebooks."""

import csv
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
from shutil import copyfile
import subprocess
import sys
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from group_recipes import CHANGES, DESCRIPTIONS, GROUP_NAMES, GROUPS, allocate_run, controls_for, preceding_task, recipe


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


def source_run(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"Supply one exact Drive run ID, received {name!r}")
    folder = root / "configs" / name
    meta = folder / "run.json"
    if meta.is_file():
        record = json.loads(meta.read_text())
        if record.get("run_id") != name or record.get("schema") != 1:
            raise ValueError(f"Unknown run record for {name}")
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
    if record["kind"] != "training" or record["task"] not in CHANGES or record["status"] != "complete":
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


def sft_owner(root, record):
    if record["task"] != "T03" or record["kind"] != "training":
        raise ValueError("Select the T03 run that saved the supervised adapter")
    owner = source_run(root, record["sft_run"])
    if owner["task"] != "T03" or owner["sft_run"] != owner["run_id"]:
        raise ValueError("Inconsistent T03 supervised-stage lineage")
    return owner["run_id"], checked_adapter(root, owner["run_id"], "sft-adapter")


def audit_predictions(kit, split, path):
    parser = runpy.run_path(str(kit / "reward.py"))
    gold = read_rows(kit / f"{split}.csv")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Predictions must have the id,answer header")
        predicted = list(reader)
    traces = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
    truth_ids = [r["id"] for r in gold]
    expected_rows = 300 if split == "validation" else 600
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
    metrics = {}
    for level in ("all", "easy", "medium", "hard"):
        pairs = [(int(g["answer"]), int(p["answer"])) for g, p in zip(gold, predicted, strict=True)
                 if level == "all" or g["difficulty"] == level]
        correct = sum(a == b and b != parser["INVALID"] for a, b in pairs)
        invalid = sum(b == parser["INVALID"] for _, b in pairs)
        metrics[level] = {"rows": len(pairs), "correct": correct, "accuracy": correct / len(pairs),
                          "invalid": invalid, "valid_wrong": len(pairs) - correct - invalid,
                          "wrong_42": sum(b == 42 and a != 42 for a, b in pairs)}
    return metrics


def paired(kit, reference, candidate):
    gold = read_rows(kit / "validation.csv")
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
            "delta_percentage_points": 100 * (len(wins) - len(losses)) / len(gold)}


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


def run_task(group, task, kit, seed=42, source_id="", control_ids=(), *,
             expected_parent=None, change="", parameters=None):
    if task not in GROUPS[group]:
        raise ValueError(f"{task} is outside group {group}. Choose from {GROUPS[group]}")
    root = drive_results()
    selected = source_run(root, source_id) if source_id else None
    if task in ("Q01", "Q02", "Q03") and selected is None:
        raise ValueError(f"{task} needs an exact source run ID from Drive")
    if selected and task not in ("Q01", "Q02", "Q03", "T03", "T18"):
        raise ValueError(f"{task} must start from the frozen base")
    if task == "Q03" and selected["task"] != "T03":
        raise ValueError("Q03 compares prompts on a completed T03 adapter")
    parent_task = preceding_task(task, selected["task"] if selected else None)
    if expected_parent is not None and expected_parent != parent_task:
        raise ValueError(f"Notebook declares from{expected_parent}, but this run requires from{parent_task}")
    kind = "evaluation" if task.startswith("Q") or (task == "T18" and selected) else "training"
    default_change = DESCRIPTIONS[task] + ("-rescore" if task == "T18" and selected else "")
    if kind == "evaluation" and parameters:
        raise ValueError("Evaluation uses the saved adapter's settings")
    if parameters and (not change or change == default_change):
        raise ValueError("Set a distinct CHANGE suffix for parameter variations under this task")
    description = change or default_change
    if kind == "training" and seed != 42 and description == default_change:
        description = f"{description}-seed{seed}"
    settings = recipe(task, parameters) if task in CHANGES else None
    controls = [source_run(root, name) for name in dict.fromkeys(control_ids)]
    for control in controls:
        if control["task"] not in controls_for(task) or control["status"] != "complete":
            raise ValueError(f"Invalid comparison for {task}: {control['run_id']}")
        original = root / "evaluations" / "validation" / control["run_id"] / "predictions.csv"
        audit_predictions(kit, "validation", original)
        if task == "T18":
            final_adapter(root, control)
    input_adapter = None
    owner = None
    if selected:
        if task in ("T03", "Q02"):
            owner, input_adapter = sft_owner(root, selected)
            if task == "T03":
                if parameters and "sft_epochs" in parameters:
                    raise ValueError("A saved supervised adapter already fixes the SFT epochs")
                saved = source_run(root, owner)["settings"]
                if (settings.rank, settings.alpha, list(settings.targets)) != (
                        saved["rank"], saved["alpha"], saved["targets"]):
                    raise ValueError("Use the saved supervised adapter's rank, alpha and target projections")
        else:
            if task == "T18" and selected["task"] != "T18":
                raise ValueError("Reopen T18 only with a completed T18 training run")
            input_adapter = final_adapter(root, selected)

    started = datetime.now(ZoneInfo("America/New_York"))
    cfg = allocate_run(root / "configs", GROUP_NAMES[group], task, parent_task, description, started)
    name = cfg.name
    logs = root / "logs" / name
    logs.mkdir(parents=True)
    trained = root / "checkpoints" / name
    val = root / "evaluations" / "validation" / name
    test = root / "evaluations" / "test" / name
    record = {"schema": 1, "run_id": name, "kind": kind, "group": group, "task": task,
              "started_at": started.isoformat(), "from_task": parent_task,
              "seed": selected["seed"] if selected and kind == "evaluation" else seed,
              "source_run": source_id or None, "controls": list(dict.fromkeys(control_ids)),
              "control_seeds": {c["run_id"]: c.get("seed") for c in controls},
              "pending_control_tasks": [t for t in controls_for(task) if t not in {c["task"] for c in controls}],
              "change": description, "parameter_overrides": parameters or {},
              "settings": (selected.get("settings") if task == "T18" and selected else
                           asdict(settings) if settings else None), "status": "running",
              "prompt": settings.prompt if settings else (selected or {}).get("prompt", "starter"),
              "greedy_max_new_tokens": 64}
    if task == "Q03":
        record["prompt"] = "one_intermediate"
    if task in ("Q02", "T03"):
        record["sft_run"] = owner or name
    if task == "T03":
        record["sft_settings"] = {"epochs": settings.sft_epochs, "optimizer": "adamw_torch", "lr": 5e-5,
                                  "scheduler": "linear", "warmup_steps": 0, "effective_batch": 8,
                                  "updates": 225 * settings.sft_epochs, "targets": "FINAL: <provided answer> followed by EOS"}
    if task == "T03" and owner:
        record["sft_settings"] = source_run(root, owner)["sft_settings"]

    def worker(stage, *args, code=cfg):
        drive_results()
        execute([sys.executable, "-B", "-u", code / "group_model.py", stage, "--kit", kit, *args], cfg, logs)

    def evaluate(path, split, adapter, template, source=None):
        code = root / "configs" / source["run_id"] if source else cfg
        path.parent.mkdir(parents=True, exist_ok=True)
        if source and source.get("legacy") and template == "starter":
            drive_results()
            execute([sys.executable, "-B", "-u", code / "baseline.py", "predict", "--data",
                     kit / f"{split}.csv", "--output", path, "--adapter", adapter], cfg, logs)
        else:
            if source and source.get("legacy"):
                code = cfg  # Verified course code plus the team's alternate prompt.
            args = ["--output", path, "--split", split, "--prompt", template]
            if adapter:
                args += ["--adapter", adapter]
            worker("predict", *args, code=code)
        metrics = audit_predictions(kit, split, path)
        write_json(path.with_suffix(".metrics.json"), metrics)
        print(f"{path}\n{json.dumps(metrics, indent=2)}", flush=True)

    def training(stage, target, adapter=None):
        args = ["--task", task, "--seed", seed, "--output", target, "--logs", logs / stage]
        if parameters:
            args += ["--parameters", json.dumps(parameters, sort_keys=True)]
        if adapter:
            args += ["--adapter", adapter]
        worker(stage, *args)

    write_json(cfg / "run.json", record)
    print(f"Run {name}", flush=True)
    try:
        for file in TOOLS:
            copyfile(Path(__file__).parent / file, cfg / file)
        for file in COURSE_CODE:
            copyfile(kit / file, cfg / file)
        predictions = val / "predictions.csv"
        if task == "Q01":
            predictions = test / f"{name}_submission.csv"
            evaluate(predictions, "test", input_adapter, selected["prompt"], selected)
        elif task == "Q03":
            evaluate(predictions, "validation", input_adapter, record["prompt"])
            reference = root / "evaluations" / "validation" / selected["run_id"] / "predictions.csv"
            write_json(val / "prompt-effect.json", paired(kit, reference, predictions))
        elif task == "Q00":
            print("Frozen base: 0 trainable parameters", flush=True)
            evaluate(predictions, "validation", None, "starter")
        elif task == "Q02":
            evaluate(predictions, "validation", input_adapter, "starter", source_run(root, owner))
        elif selected and task == "T18":
            evaluate(predictions, "validation", input_adapter, "without_example", selected)
        else:
            if task == "T03":
                if not input_adapter:
                    input_adapter = trained / "sft-adapter"
                    training("sft", input_adapter)
                intermediate = run_task(group, "Q02", kit, seed=seed, source_id=name)
                record["sft_evaluation_run"] = intermediate["run_id"]
                before = Path(intermediate["predictions"])
                write_json(cfg / "run.json", record)
            training("grpo", trained / "adapter", input_adapter)
            evaluate(predictions, "validation", trained / "adapter", settings.prompt)
            if task == "T03":
                write_json(val / "compared-to-Q02.json", paired(kit, before, predictions))

        for control in controls:
            parent = control["run_id"]
            comparison_dir = val / "controls" / parent
            original = root / "evaluations" / "validation" / parent / "predictions.csv"
            if task == "T18":
                alternate = comparison_dir / "without-example.csv"
                evaluate(alternate, "validation", final_adapter(root, control), "without_example", control)
                write_json(comparison_dir / "prompt-effect.json", paired(kit, original, alternate))
                original = alternate
            write_json(comparison_dir / "training-effect.json", paired(kit, original, predictions))
        record.update(status="complete", predictions=str(predictions))
    except BaseException as exc:
        record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(cfg / "run.json", record)
    return record
