"""Re-evaluate the L4-trained T40 step-275 adapter under Q12's fixed official validation protocol."""
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SOURCE = "12-04-12-42_C_sft-grpo-T40-fromT39-partials"
MAC_CHECK = "12-04-14-23_F_prompt-generation-Q12-fromT40-holdout"
HELPERS = "12-04-15-12_C_sft-grpo-T44-fromT40-uniform"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    import torch
    import transformers
    import peft
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    assert torch.cuda.get_device_name(0) == "NVIDIA L4" and torch.cuda.is_bf16_supported()
    drive = Path("/content/drive/MyDrive/DL_Project2")
    result = drive / "result"
    batch=drive / "Archive/tools/hw-t39-followups-v3-20261204"
    assert json.loads((batch/"T41-targeted-low43.json").read_bytes())["run_id"]=="12-04-16-38_A_baseline-optimization-T41-fromT39-targeted-low43"
    assert (result/"evaluations/checks/12-04-16-38_A_baseline-optimization-T41-fromT39-targeted-low43/nonweight-sha256.json").is_file()
    kit = drive / "Archive/project2_starterkit"
    helpers = result / "configs" / HELPERS
    weights = result / "checkpoints" / SOURCE / "grpo/step-0275"
    checksum = {
        weights / "adapter_model.safetensors": "a4b714832ca3518f6bd73ecb83ddbbd8750193b8d487def54e09f63ee120fd6e",
        weights / "adapter_config.json": "d27c147b706ed5788c05603440d9be1e7dda1b94c449825cdd229170def7e835",
        kit / "validation.csv": "0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731",
        kit / "reward.py": "2230f95ef6b24b0a17a1f07a4ece3fb43585f52d354d0ee8ac76fca83982e9db",
        helpers / "prompt_holdout.py": "3846f082f64d68f336b3f9cf3de0253d354dc00ada7453b86e23be4e3d684f05",
        helpers / "group_workflow.py": "2f66b750c0c37d6aedf0bb27b2946eb64c965db7f31c1f5afac93c70c2fef19a",
        helpers / "group_recipes.py": "e023a24cb0ba4a62fe082b70c5e0c5ff662b6348d8550b2c6f07f707aab95919",
    }
    for path, expected in checksum.items():
        if digest(path) != expected:
            raise ValueError(f"Input checksum differs for {path.name}")
    sys.path[:0] = [str(helpers), str(kit)]
    from prompt_holdout import BASE, REVISION, BASE_WEIGHTS_SHA256, CONTROL, evaluate_split
    from group_workflow import audit_predictions, paired

    previous = result / "evaluations/holdout" / MAC_CHECK
    protocol = json.loads((previous / "protocol.json").read_bytes())
    assert protocol["adapter_sha256"] == digest(weights / "adapter_model.safetensors")
    assert protocol["base_revision"] == REVISION and protocol["base_sha256"] == BASE_WEIGHTS_SHA256
    assert (protocol["batch"], protocol["max_new_tokens"], protocol["num_beams"], protocol["do_sample"]) == (8, 128, 1, False)
    assert json.loads((previous / "selection.json").read_bytes())["chosen"] == CONTROL
    refs = {"original_l4": result / "evaluations/validation" / SOURCE / "predictions.csv",
            "m4_pro": previous / "validation" / CONTROL / "predictions.csv"}
    assert [audit_predictions(kit, "validation", f)["all"]["correct"] for f in refs.values()] == [296, 297]
    final = result / "evaluations/validation" / MAC_CHECK / "l4-replay"
    receipt = final / "replay.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_bytes())
        assert saved["checkpoint"] == "step-0275" and saved["adapter_sha256"] == protocol["adapter_sha256"]
        assert all(digest(final / name) == sha for name, sha in saved["output_sha256"].items())
        print("Verified existing replay", saved["correct"], flush=True)
        return
    base_dir = Path(snapshot_download(BASE, revision=REVISION, allow_patterns=[
        "config.json", "generation_config.json", "model.safetensors", "tokenizer*", "vocab.json", "merges.txt",
    ]))
    assert digest(base_dir / "model.safetensors") == BASE_WEIGHTS_SHA256
    tokenizer = AutoTokenizer.from_pretrained(base_dir, padding_side="left", local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda")
    eos = base.generation_config.eos_token_id
    end_tokens = {eos} if isinstance(eos, int) else set(eos)
    model = PeftModel.from_pretrained(base, weights).eval()
    model.requires_grad_(False)
    model.config.use_cache = True
    with tempfile.TemporaryDirectory(prefix="t40-l4-replay-", dir="/content") as work:
        output = Path(work)
        metrics = evaluate_split(kit, model, tokenizer, "cuda", end_tokens, "validation", CONTROL, output)
        assert metrics == audit_predictions(kit, "validation", output / "predictions.csv")
        assert metrics["all"]["rows"] == 300
        comparisons = {label: paired(kit, path, output / "predictions.csv") for label, path in refs.items()}
        final.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ("predictions.csv", "predictions.jsonl", "metrics.json"):
            src, dst = output / name, final / name
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert digest(src) == digest(dst)
            hashes[name] = digest(dst)
        info = {
            "training_run": SOURCE, "evaluation": MAC_CHECK, "checkpoint": "step-0275",
            "training_gpu": "NVIDIA L4", "inference_gpu": torch.cuda.get_device_name(0),
            "adapter_sha256": protocol["adapter_sha256"], "prompt": CONTROL, "greedy": True,
            "rows": 300, "correct": metrics["all"]["correct"], "invalid": metrics["all"]["invalid"],
            "base_revision": REVISION, "bfloat16": True, "max_new_tokens": 128, "batch_size": 8,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "peft": peft.__version__,
            "compared_to": {k: {field: v[field] for field in (
                "corrected","newly_missed","corrected_ids","newly_missed_ids","mcnemar_p_value"
            )} for k,v in comparisons.items()},
            "script_sha256": digest(Path(__file__)), "output_sha256": hashes,
            "finished": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        }
        pending = receipt.with_suffix(".pending")
        pending.write_text(json.dumps(info, indent=2) + "\n")
        pending.replace(receipt)
        print("T40 verified L4 replay", info["correct"], "/ 300", info["compared_to"], flush=True)


if __name__ == "__main__":
    run()
