"""Q13. Sample frozen T40 on its non-holdout multiply–subtract training questions."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

SOURCE = "12-04-12-42_C_sft-grpo-T40-fromT39-partials"
STEM = "D_grpo-reward-sampling-Q13-fromT40-partials"
SCORER = "12-04-15-12_C_sft-grpo-T44-fromT40-uniform"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
BASE_HASH = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
WEIGHT_HASH = "a4b714832ca3518f6bd73ecb83ddbbd8750193b8d487def54e09f63ee120fd6e"
SOURCE_HASHES = {
    "baseline.py": "a2c29325d8790dc055e6b4c9f8eba487816b46cc3073794dec1ffdea1bcc1284",
    "reward.py": "2230f95ef6b24b0a17a1f07a4ece3fb43585f52d354d0ee8ac76fca83982e9db",
    "group_model.py": "bdaaf7834b8f9771fb01e0d38c16dcb9cc79c8af8706b11dd24c719276f69239",
    "group_recipes.py": "65b95bee93c869cd68b17bba478fc50c21a35833d70987c245088c14d6836d5d",
    "group_workflow.py": "3859a92eacb66c0375db7433625e5129ff4e9097af8542751cfe656a236575e7",
    "pool-outside-holdout.json": "92bbf4ee9c7d9d25244faaa66736b13ef5ae4ca75ed1d79d22101e744e4ad791",
    "holdout.json": "67d05bb936721d931bf1ccd5833d38904e742191253a83956c530a28f8f2fa0d",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def training_questions(kit, cfg):
    if digest(kit / "train.csv") != "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6":
        raise ValueError("Unexpected training split")
    for name, expected in SOURCE_HASHES.items():
        if digest(cfg / name) != expected:
            raise ValueError(f"T40 source changed: {name}")
    with (kit / "train.csv").open(newline="") as stream:
        train = list(csv.DictReader(stream))
    holdout = set(json.loads((cfg / "holdout.json").read_bytes())["ids"])
    pool = set(json.loads((cfg / "pool-outside-holdout.json").read_bytes()))
    assert len(pool) == 1500 and len(holdout) == 300 and pool.isdisjoint(holdout)
    assert pool | holdout == {row["id"] for row in train}
    rows = [row for row in train if row["id"] in pool and re.fullmatch(r"\d{2} \* \d{2} - \d{2}", row["expression"])]
    assert len(rows) == len({row["id"] for row in rows}) == 250
    return rows


def summarize(rows, raw, products, parse_answer, invalid):
    draws = [json.loads(line) for line in raw.read_text().splitlines()]
    assert len(draws) == 8 * len(rows)
    groups = []
    for index, row in enumerate(rows):
        batch = draws[8 * index : 8 * index + 8]
        correct = valid_products = both = malformed = bad_format_with_products = 0
        for number, draw in enumerate(batch):
            assert (draw["id"], draw["sample"]) == (row["id"], number)
            answer = parse_answer(draw["completion"])
            right = answer != invalid and answer == int(row["answer"])
            assert answer == draw["prediction"] and right == draw["correct"]
            prefix = products(row["expression"], draw["completion"])
            correct += right
            valid_products += prefix
            both += right and prefix
            malformed += answer == invalid
            bad_format_with_products += prefix and answer == invalid
        groups.append(dict(id=row["id"], expression=row["expression"], correct=correct,
                           two_products=valid_products, products_correct_final=both,
                           products_wrong_final=valid_products-both, invalid=malformed,
                           products_invalid=bad_format_with_products))
    strict = [g for g in groups if g["products_correct_final"] and g["products_wrong_final"]]
    metrics = dict(
        groups=len(groups), draws=len(draws),
        primary_mixed_groups=len(strict),
        mixed_with_valid_numeric_error=sum(g["products_wrong_final"] > g["products_invalid"] for g in strict),
        at_least_one_verified=sum(g["two_products"] >= 1 for g in groups),
        at_least_two_verified=sum(g["two_products"] >= 2 for g in groups),
        all_eight_verified=sum(g["two_products"] == 8 for g in groups),
        all_eight_verified_and_mixed=sum(g["two_products"] == 8 for g in strict),
        verified_correct_only=sum(g["products_correct_final"] > 0 and g["products_wrong_final"] == 0 for g in groups),
        verified_wrong_only=sum(g["products_correct_final"] == 0 and g["products_wrong_final"] > 0 for g in groups),
        no_verified=sum(g["two_products"] == 0 for g in groups),
        mixed_regardless_of_products=sum(0 < g["correct"] < 8 for g in groups),
        correct_histogram=dict(sorted(Counter(g["correct"] for g in groups).items())),
        verified_draws=sum(g["two_products"] for g in groups),
        verified_draws_correct=sum(g["products_correct_final"] for g in groups),
        verified_draws_wrong=sum(g["products_wrong_final"] for g in groups),
        verified_draws_invalid=sum(g["products_invalid"] for g in groups),
        invalid_draws=sum(g["invalid"] for g in groups),
    )
    assert sum(metrics[k] for k in ("primary_mixed_groups","verified_correct_only","verified_wrong_only","no_verified")) == len(rows)
    return groups, metrics


def run(run_id):
    from huggingface_hub import snapshot_download
    import torch, transformers, peft

    mount = Path("/content/drive")
    if not mount.is_mount() or torch.cuda.get_device_name(0) != "NVIDIA L4" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the mounted Project 2 Drive on its Colab L4")
    root = mount / "MyDrive/DL_Project2"
    result = root / "result"
    cfg = result / "configs" / SOURCE
    kit = root / "Archive/project2_starterkit"
    rows = training_questions(kit, cfg)
    adapter = result / "checkpoints" / SOURCE / "grpo/step-0275"
    assert digest(adapter / "adapter_model.safetensors") == WEIGHT_HASH
    assert digest(adapter / "adapter_config.json") == "d27c147b706ed5788c05603440d9be1e7dda1b94c449825cdd229170def7e835"
    scorer = result / "configs" / SCORER
    assert digest(scorer / "carry_continuation.py") == "8b867bb4a3b783c949c63bbb2c96c034e020705689ba3f5deff1a71715b8d217"
    sys.path[:0] = [str(cfg), str(scorer)]
    import baseline
    from group_model import sample
    from group_workflow import write_json
    from group_recipes import allocate_run
    from carry_continuation import two_true_products
    from reward import parse_answer, INVALID

    if run_id is None:
        output_cfg = allocate_run(result / "configs", "D_grpo-reward-sampling", "Q13", "T40", "g8", notebook_feature="partials")
    else:
        if not re.fullmatch(r"\d\d-\d\d-\d\d-\d\d_" + STEM + r"-g8(?:-r\d+)?", run_id):
            raise ValueError("Invalid Q13 run ID")
        output_cfg = result / "configs" / run_id
        output_cfg.mkdir(exist_ok=True)
    run_id = output_cfg.name
    output = result / "evaluations/train" / run_id
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(ZoneInfo("America/New_York")).isoformat()
    print("Q13", run_id, "on", torch.cuda.get_device_name(0), flush=True)
    script = output_cfg / Path(__file__).name
    if script.exists() and digest(script) != digest(Path(__file__)):
        raise ValueError("Cannot resume with a different script")
    if not script.exists():
        shutil.copyfile(__file__, script)
    pool_file = output_cfg / "pool.json"
    ids = [row["id"] for row in rows]
    if pool_file.exists() and json.loads(pool_file.read_bytes()) != ids:
        raise ValueError("Existing pool differs")
    write_json(pool_file, ids)
    base = Path(snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=REVISION, allow_patterns=[
        "model.safetensors", "config.json", "generation_config.json", "tokenizer*", "vocab.json", "merges.txt"
    ]))
    assert digest(base / "model.safetensors") == BASE_HASH
    baseline.MODEL = str(base)
    raw = output / "completions.jsonl"
    protocol = dict(run_id=run_id, task="Q13", source=SOURCE, step=275, adapter_sha256=WEIGHT_HASH, base_revision=REVISION,
                    base_sha256=BASE_HASH, sampler_sha256=SOURCE_HASHES["group_model.py"], script_sha256=digest(script),
                    scorer_sha256=digest(scorer/"carry_continuation.py"), train_pool_sha256=digest(pool_file),
                    gpu=torch.cuda.get_device_name(0), dtype="bf16", seed=42, temperature=1.0, top_p=1.0,
                    top_k=None, max_new_tokens=128, prompt="one_step_per_line", draws_per_question=8, questions=250,
                    torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__,
                    primary="At least one correct and one incorrect final answer among draws with two verified partial products for the same question.")
    protocol_path = output_cfg / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError("Existing protocol differs")
    write_json(protocol_path, protocol)
    if not raw.exists():
        sample(SimpleNamespace(seed=42, kit=kit, pool=pool_file, adapter=adapter, output=output,
                               samples=8, max_new_tokens=128, temperature=1.0, prompt="one_step_per_line"))
    groups, metrics = summarize(rows, raw, two_true_products, parse_answer, INVALID)
    group_file = output / "groups.csv"
    with group_file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    assert digest(adapter / "adapter_model.safetensors") == WEIGHT_HASH
    summary = dict(protocol=protocol, counts=metrics, sha256={p.name:digest(p) for p in (raw,group_file)},
                   started=started, finished=datetime.now(ZoneInfo("America/New_York")).isoformat())
    write_json(output / "summary.json", summary)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Resume this exact diagnostic ID")
    run(parser.parse_args().run_id)
