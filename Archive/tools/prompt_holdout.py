"""Compare fixed prompts on a training holdout using the T40 record adapter."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

from group_recipes import prompt_for
from group_workflow import audit_predictions, paired, split_rows

SOURCE = "12-04-12-42_C_sft-grpo-T40-fromT39-partials"
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
BASE_WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
CONTROL = "one_step_per_line"
PROMPTS = (CONTROL, "split_multiplication", "finish_operations")
RULE = (
    "A candidate must gain at least two correct holdout answers, solve at least as many "
    "multiply–subtract questions and produce no additional invalid answers. Pick the highest "
    "eligible overall score. Ties follow the listed prompt order. Otherwise keep the control."
)


def messages(expression, prompt):
    if prompt == "finish_operations":
        return [
            {
                "role": "user",
                "content": f"Calculate {expression}. Use standard order of operations. "
                "Write one operation per line, with no other text. Keep the place values aligned and "
                "finish every operation in the expression. The last line must be FINAL: followed by the integer answer.",
            }
        ]
    return prompt_for(expression, prompt)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def choose(metrics):
    baseline = metrics[CONTROL]
    hard = "DD * DD - DD"
    eligible = [
        k
        for k in PROMPTS[1:]
        if metrics[k]["all"]["correct"] >= baseline["all"]["correct"] + 2
        and metrics[k]["templates"][hard]["correct"] >= baseline["templates"][hard]["correct"]
        and metrics[k]["all"]["invalid"] <= baseline["all"]["invalid"]
    ]
    return max(eligible, key=lambda k: metrics[k]["all"]["correct"]) if eligible else CONTROL


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate_split(kit, model, tok, device, ends, split, name, folder):
    import torch
    from reward import parse_answer

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "predictions.csv"
    raw = path.with_suffix(".jsonl")
    ready = folder / "metrics.json"
    if ready.is_file():
        checked = audit_predictions(kit, split, path)
        assert checked == json.loads(ready.read_bytes())
        return checked
    rows = split_rows(kit, split)
    work = folder / "generation.jsonl"
    written = []
    if raw.is_file() and not work.exists():
        work = raw
    if work.is_file():
        written = [json.loads(line) for line in work.read_text().splitlines()]
        assert [r["id"] for r in written] == [r["id"] for r in rows[: len(written)]]
    started = monotonic()
    with work.open("a") as stream:
        for start in range(len(written), len(rows), 8):
            batch = rows[start : start + 8]
            texts = [
                tok.apply_chat_template(
                    messages(row["expression"], name), tokenize=False, add_generation_prompt=True
                )
                for row in batch
            ]
            inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            with torch.inference_mode():
                seq = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    num_beams=1,
                    num_return_sequences=1,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
            generated = seq[:, inputs["input_ids"].shape[1] :].cpu()
            completions = tok.batch_decode(generated, skip_special_tokens=True)
            for row, completion, ids in zip(batch, completions, generated.tolist(), strict=True):
                finish = next((i + 1 for i, token in enumerate(ids) if token in ends), None)
                record = {
                    "id": row["id"],
                    "completion": completion,
                    "prediction": parse_answer(completion),
                    "tokens": len(ids) if finish is None else finish,
                    "finished": finish is not None,
                }
                stream.write(json.dumps(record) + "\n")
                written.append(record)
            stream.flush()
            if len(written) % 80 == 0 or len(written) == len(rows):
                print(split, name, len(written), len(rows), round(monotonic() - started, 1), flush=True)
    assert len(written) == len(rows)
    work.replace(raw)
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "answer"])
        writer.writerows((x["id"], x["prediction"]) for x in written)
    checked = audit_predictions(kit, split, path)
    save(ready, checked)
    return checked


def run(project, base_dir, output, device, mode):
    import torch, transformers, peft
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    kit = project / "Archive/project2_starterkit"
    sys.path.insert(0, str(kit))

    if mode == "test" and not (output / "selection.json").is_file():
        raise ValueError("Freeze the holdout choice before generating test outputs")
    manifest = json.loads((project / "result/manifests" / (SOURCE + "_winning-adapter.json")).read_bytes())
    adapter = project / manifest["local_path"]
    assert manifest["selected_checkpoint"] == "step-0275"
    for name, record in manifest["files"].items():
        if fingerprint(adapter / name) != record["sha256"]:
            raise ValueError(f"Adapter file changed: {name}")
    if fingerprint(base_dir / "model.safetensors") != BASE_WEIGHTS_SHA256:
        raise ValueError("Unexpected base model")
    if device != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA L4" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("H.W. model generation requires a Colab NVIDIA L4 with bf16 support")
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    ends = base.generation_config.eos_token_id
    ends = {ends} if isinstance(ends, int) else set(ends)
    model = PeftModel.from_pretrained(base, adapter).eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    config = {
        "source": SOURCE,
        "checkpoint": "step-0275",
        "adapter_sha256": manifest["files"]["adapter_model.safetensors"]["sha256"],
        "base": BASE,
        "base_revision": REVISION,
        "base_sha256": BASE_WEIGHTS_SHA256,
        "device": device,
        "dtype": "bf16",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "batch": 8,
        "max_new_tokens": 128,
        "do_sample": False,
        "num_beams": 1,
        "prompts": list(PROMPTS),
        "rule": RULE,
    }
    configfile = output / "protocol.json"
    if configfile.exists() and json.loads(configfile.read_bytes()) != config:
        raise ValueError("Existing run protocol differs")
    save(configfile, config)

    from functools import partial

    evaluate = partial(evaluate_split, kit, model, tok, device, ends)

    if mode == "holdout":
        scores = {name: evaluate("holdout", name, output / "holdout" / name) for name in PROMPTS}
        winner = choose(scores)
        selection = {"chosen": winner, "rule": RULE, "holdout": scores}
        save(output / "selection.json", selection)
        print(
            "holdout", [(k, v["all"]["correct"]) for k, v in scores.items()], "selected", winner, flush=True
        )
        for name in dict.fromkeys((CONTROL, winner)):
            result = evaluate("validation", name, output / "validation" / name)
            print("validation", name, result["all"], flush=True)
        l4 = project / "result/evaluations/validation" / SOURCE / "predictions.csv"
        out = output / "validation" / CONTROL / "predictions.csv"
        save(output / "local-control-vs-l4.json", paired(kit, l4, out))
    else:
        # The competition split has no labels. Only row integrity, completion and parser checks are computed here.
        winner = json.loads((output / "selection.json").read_bytes())["chosen"]
        private = project / "Archive/test_result_artifacts" / output.name
        evaluate("test", winner, private)
        print("audited 600 test predictions", winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("holdout", "test"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda",), required=True)
    a = parser.parse_args()
    run(a.project.resolve(), a.base_dir.resolve(), a.output.resolve(), a.device, a.mode)
