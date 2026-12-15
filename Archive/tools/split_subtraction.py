"""Collect model-written split-subtraction solutions for the matched T44 focused training questions."""

from pathlib import Path
import json
from hashlib import sha256
import re

from carry_continuation import schedule_for
from group_recipes import holdout_ids
from group_workflow import read_rows
from partial_product_traces import EQUATION, HARD, verified
from prompt_holdout import BASE_WEIGHTS_SHA256, SOURCE, fingerprint, save
from verified_replay import replay_data

MIN_COVERAGE = 40
ROUNDS = (("units-first", 8, 1241), ("tens-first", 16, 1242))


def verified_split(row, completion):
    """Check that five numerical equations and the final line form one correct calculation."""
    text = completion.translate(str.maketrans("×−", "*-"))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    expression = HARD.fullmatch(row["expression"])
    if not expression or len(lines) != 6:
        return False
    _, _, c = map(int, expression.groups())
    units = c % 10
    if not units or not re.fullmatch(r"FINAL:\s*" + re.escape(str(row["answer"])), lines[-1]):
        return False
    equations = [EQUATION.fullmatch(line) for line in lines[2:5]]
    if not all(equations):
        return False
    add, tens, ones = equations
    if (add[2], tens[2], ones[2]) != ("+", "-", "-"):
        return False
    product, tens_start, tens_amt, middle = int(add[4]), int(tens[1]), int(tens[3]), int(tens[4])
    if (tens_start, tens_amt, middle) != (product, c - units, product - (c - units)):
        return False
    if (int(ones[1]), int(ones[3]), int(ones[4])) != (middle, units, middle - units):
        return False
    if int(ones[4]) != int(row["answer"]):
        return False
    # The existing verifier checks both decomposed products, their sum and all operand links.
    standard = "\n".join([*lines[:3], f"{product} - {c} = {ones[4]}", lines[-1]])
    return verified(row, standard)


def instruction(expression, mode):
    a, b, c = map(int, HARD.fullmatch(expression).groups())
    parts = [b % 10, b - b % 10]
    if mode == "tens-first":
        parts.reverse()
    elif mode != "units-first":
        raise ValueError("Unknown training collection order")
    return (
        f"Solve {expression}. Fill in these six lines. Add the partial products, "
        "then subtract the tens and the ones separately. Each blank must be a number.\n"
        f"{a} * {parts[0]} = ___\n{a} * {parts[1]} = ___\n___ + ___ = ___\n"
        f"___ - {c - c%10} = ___\n___ - {c%10} = ___\nFINAL: ___"
    )


def inputs(project):
    rows = read_rows(project / "Archive/project2_starterkit/train.csv")
    holdout = set(holdout_ids(rows))
    rows = [r for r in rows if r["id"] not in holdout]
    groups = [
        json.loads(s)
        for s in (project / "result/logs" / SOURCE / "grpo/groups.jsonl").read_text().splitlines()
    ]
    focus, _ = schedule_for(rows, groups)
    original = replay_data(rows, groups, focus, project / "result/configs" / SOURCE, "focused")
    lookup = {r["id"]: r for r in rows}
    eligible = {e["id"]: lookup[e["id"]] for e in original[3::4] if int(e["expression"].split()[-1]) % 10}
    if len(eligible) != 46:
        raise ValueError("Expected 46 matched T44 training IDs with nonzero subtrahend units")
    return original, eligible


def checked_examples(project, folder):
    original, rows = inputs(project)
    report = json.loads((folder / "coverage.json").read_bytes())
    if report["covered"] < MIN_COVERAGE or report["eligible"] != len(rows):
        raise ValueError("Insufficient verified, matched training demonstrations")
    traces = json.loads((folder / "verified.json").read_bytes())
    assert len(traces) == report["covered"] and set(traces) <= rows.keys()
    assert all(verified_split(rows[key], target) for key, target in traces.items())
    return [{**e, "completion": traces.get(e["id"], e["completion"])} for e in original]


def replay_label_instruction(row, original):
    """Condition the training teacher on its prior work and the provided training label."""
    assert verified(row, original)
    first = [line.strip() for line in original.splitlines() if line.strip()][:3]
    product = first[-1].split("=")[-1].strip()
    c = int(HARD.fullmatch(row["expression"]).group(3))
    label = str(row["answer"])
    return (
        f"Calculate {row['expression']}. Use standard order of operations. Write one operation per line, "
        f"with no other text. The last line must be FINAL: {label}. "
        "Copy the first three equations below exactly. Complete the two subtraction equations by "
        "subtracting the tens first, then the ones. Replace each question mark with a number.\n"
        + "\n".join(first)
        + f"\n{product} - {c-c%10} = ?\n? - {c%10} = {label}\nFINAL: {label}"
    )


def collect(project, base_dir, device, folder, collection="blind"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import PeftModel

    original, rows = inputs(project)
    teachers = {e["id"]: e["completion"] for e in original}
    if collection not in ("blind", "replay-label"):
        raise ValueError("Choose a registered training collection method")
    manifest = json.loads((project / "result/manifests" / (SOURCE + "_winning-adapter.json")).read_bytes())
    adapter = project / manifest["local_path"]
    assert manifest["selected_checkpoint"] == "step-0275"
    assert fingerprint(base_dir / "model.safetensors") == BASE_WEIGHTS_SHA256
    assert (
        fingerprint(adapter / "adapter_model.safetensors")
        == manifest["files"]["adapter_model.safetensors"]["sha256"]
    )
    if device != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA L4" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("H.W. training sample collection requires a Colab NVIDIA L4 with bf16 support")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "coverage.json").is_file():
        return json.loads((folder / "coverage.json").read_bytes())
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_dir, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model = PeftModel.from_pretrained(base, adapter).eval()
    eos = model.generation_config.eos_token_id
    ends = {eos} if isinstance(eos, int) else set(eos)
    keep = {}
    rounds = []
    total = 0
    protocol = (
        ROUNDS if collection == "blind" else (("pilot", 8, 1841), ("extend", 8, 1842), ("retry", 16, 1843))
    )
    pilot = sorted(rows, key=lambda key: sha256(("T46-pilot|" + key).encode()).digest())[:8]
    for number, (mode, draws, seed) in enumerate(protocol, 1):
        pending = sorted(rows.keys() - keep.keys())
        if mode == "pilot":
            pending = pilot
        elif mode == "extend":
            if len(keep) < 6:
                break
            pending = sorted(rows.keys() - set(pilot))

        if not pending:
            break
        for index, key in enumerate(pending):
            # Independent per-ID seeds and atomic files permit a restart at an unchanged question.
            path = folder / "draws" / f"round-{number}-{key}.json"
            if not path.exists():
                set_seed(seed + index)
                question = (
                    replay_label_instruction(rows[key], teachers[key])
                    if collection == "replay-label"
                    else instruction(rows[key]["expression"], mode)
                )
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": question}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                results = []
                for start in range(0, draws, 8):
                    batch = tok(
                        [prompt] * min(8, draws - start),
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    ).to(device)
                    with torch.inference_mode():
                        seq = model.generate(
                            **batch,
                            do_sample=True,
                            num_beams=1,
                            temperature=0.8,
                            top_p=0.95,
                            max_new_tokens=128,
                            pad_token_id=tok.pad_token_id,
                            use_cache=True,
                        )
                    seq = seq[:, batch["input_ids"].shape[1] :].cpu()
                    for tokens, text in zip(
                        seq.tolist(), tok.batch_decode(seq, skip_special_tokens=True), strict=True
                    ):
                        end = next((i + 1 for i, v in enumerate(tokens) if v in ends), None)
                        results.append(
                            {
                                "completion": text,
                                "finished": end is not None,
                                "tokens": end or len(tokens),
                                "verified": bool(end and verified_split(rows[key], text)),
                            }
                        )
                save(path, {"id": key, "round": number, "mode": mode, "seed": seed + index, "draws": results})
            data = json.loads(path.read_bytes())
            assert (data["id"], data["round"], data["mode"], data["seed"], len(data["draws"])) == (
                key,
                number,
                mode,
                seed + index,
                draws,
            )
            for d in data["draws"]:
                assert d["verified"] == (d["finished"] and verified_split(rows[key], d["completion"]))
                if d["verified"]:
                    keep.setdefault(key, d["completion"])
            total += draws
        rounds.append({"round": number, "mode": mode, "draws": len(pending) * draws, "covered": len(keep)})
        save(folder / "progress.json", rounds)
        print(rounds[-1], flush=True)
    save(folder / "verified.json", keep)
    report = {
        "teacher": SOURCE,
        "checkpoint": "step-0275",
        "eligible": len(rows),
        "covered": len(keep),
        "required": MIN_COVERAGE,
        "collection": collection,
        "pilot_ids": pilot if collection == "replay-label" else [],
        "passed": len(keep) >= MIN_COVERAGE,
        "draws": total,
        "rounds": rounds,
        "holdout_overlap": 0,
    }
    save(folder / "coverage.json", report)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=["cuda"])
    parser.add_argument("--collection", choices=["blind", "replay-label"], default="blind")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(
        collect(
            args.project.resolve(),
            args.base_dir.resolve(),
            args.device,
            args.output.resolve(),
            args.collection,
        )
    )
