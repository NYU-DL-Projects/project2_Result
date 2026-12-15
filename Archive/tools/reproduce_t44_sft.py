"""Audit T44 uniform SFT's published validation outputs or regenerate them from the saved adapter."""

import argparse
import hashlib
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RUN = "12-04-15-12_C_sft-grpo-T44-fromT40-uniform"
KIT = PROJECT / "Archive/project2_starterkit"
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(PROJECT / "result/configs" / RUN))
from prompt_holdout import BASE, BASE_WEIGHTS_SHA256, CONTROL, REVISION, evaluate_split
from group_workflow import audit_predictions


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("audit", help="Reparse the published answers and compare with the official labels.")
    replay = sub.add_parser("generate", help="Generate fresh validation predictions from the saved SFT weights.")
    replay.add_argument("--drive", required=True, type=Path, help="Mounted DL_Project2 directory")
    replay.add_argument("--device", required=True, choices=("cuda",))
    replay.add_argument("--output", required=True, type=Path, help="New directory for fresh predictions")
    args = parser.parse_args()
    if args.action == "audit":
        for split in ("validation", "holdout"):
            csv = PROJECT / "result/evaluations" / split / RUN / "sft/predictions.csv"
            m = audit_predictions(KIT, split, csv)
            print(f"{split}: {m['all']['correct']}/{m['all']['rows']}, {m['all']['invalid']} invalid")
        return

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose an empty output directory for an independent replay")
    if not (torch.cuda.is_available() and torch.cuda.get_device_name(0) == "NVIDIA L4" and torch.cuda.is_bf16_supported()):
        parser.error("Select a Colab NVIDIA L4 with bf16 support")
    weights = args.drive / "result/checkpoints" / RUN / "sft"
    expected = {
        "adapter_model.safetensors": "36cba319c989cd56982db6c1b27d45c14117245517747f0487924ee463b34da3",
        "adapter_config.json": "110b78a8245a869a51834f90d54a00703aa6fde40429bb44ae3f5cc11f0d3bdd",
    }
    for filename, digest in expected.items():
        if not (weights / filename).is_file() or sha(weights / filename) != digest:
            parser.error(f"Missing or mismatched T44 uniform SFT file: {filename}")
    base_dir = Path(snapshot_download(BASE, revision=REVISION, allow_patterns=[
        "config.json", "generation_config.json", "model.safetensors", "tokenizer*", "vocab.json", "merges.txt",
    ]))
    if sha(base_dir / "model.safetensors") != BASE_WEIGHTS_SHA256:
        parser.error("Base weights do not match the recorded course model")
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(args.device)
    model = PeftModel.from_pretrained(base, weights).eval()
    model.requires_grad_(False)
    eos = model.generation_config.eos_token_id
    ends = {eos} if isinstance(eos, int) else set(eos)
    m = evaluate_split(KIT, model, tok, args.device, ends, "validation", CONTROL, args.output)
    print(f"{args.device} / torch {torch.__version__}: {m['all']['correct']}/{m['all']['rows']} correct")


if __name__ == "__main__":
    main()
