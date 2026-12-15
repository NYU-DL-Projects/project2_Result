"""Q20 compares two archived prompts with identical T56 weights on the training holdout."""
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from chain_pair import BASE_REVISION, adapter_hashes
from group_recipes import allocate_run
from group_workflow import audit_predictions, drive_results, split_rows, write_json

PARENT = "12-05-17-30_C_sft-grpo-T56-fromT48-equations"
PROMPT_SOURCE = "12-05-19-32_C_sft-grpo-T58-fromT48-chains"
CHECKPOINT = "step-0100"
HASHES = {
    "adapter_config.json": "0da756273f6767829fd3b776a8071722eb6e0c11c758862269539c8e65bf0b25",
    "adapter_model.safetensors": "7bed763c9bb06d2cdbbf7daa5986933be02c5c331636ab20e2757980fcbe227f",
}


def run(kit):
    import baseline
    import torch
    from group_model import predict
    from huggingface_hub import snapshot_download

    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA L4":
        raise RuntimeError("Q20 requires a single NVIDIA L4")
    root=drive_results()
    configs=root/"configs"
    parent=json.loads((configs/PARENT/"run.json").read_bytes())
    reference=json.loads((configs/PROMPT_SOURCE/"run.json").read_bytes())
    prompts=reference["prompts"]
    if (parent["stage"]!="complete" or parent["selected"]!=CHECKPOINT or
        reference["stage"]!="complete" or reference["control"]!=PARENT or
        set(prompts)!={"strict","relaxed"} or prompts["strict"]!=parent["prompt"]):
        raise ValueError("Source checkpoint or prompt mismatch")
    adapter=root/"checkpoints"/PARENT/CHECKPOINT
    if adapter_hashes(adapter)!=HASHES:
        raise ValueError("Source adapter checksums differ")
    ids=(configs/PARENT/"training_ids.json").read_bytes()
    if sha256(ids).hexdigest()!=reference["split_sha256"]:
        raise ValueError("Training pool mismatch")
    rows=split_rows(kit,"holdout")
    if len(rows)!=300 or len(set(r["id"] for r in rows))!=300 or set(json.loads(ids)).intersection(r["id"] for r in rows):
        raise ValueError("Unexpected holdout membership")
    if list(configs.glob("*_F_prompt-generation-Q20-fromT56-chains/run.json")):
        raise FileExistsError("Inspect the existing Q20 results before retrying")
    cfg=allocate_run(configs,"F_prompt-generation","Q20","T56",notebook_feature="chains")
    rid=cfg.name
    Path("/content/q20-run-id.txt").write_text(rid)
    state=dict(run_id=rid,parent=PARENT,checkpoint=CHECKPOINT,prompt_source=PROMPT_SOURCE,source_hashes=HASHES,
               gpu=torch.cuda.get_device_name(),base_revision=BASE_REVISION,prompts=prompts,metrics={},
               split="holdout",training_pool_sha256=reference["split_sha256"],decoding=dict(do_sample=False,
               num_beams=1,num_return_sequences=1,max_new_tokens=128),training_steps=0,seconds={})
    def status(stage):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(cfg/"run.json",state);print(rid,stage,flush=True)
    def render(expression,style):
        return [{"role":"user","content":prompts[style].format(expression=expression)}]
    try:
        status("loading frozen adapter")
        baseline.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,local_files_only=True)
        for arm in ("strict","relaxed"):
            dst=root/"evaluations/holdout"/rid/arm/"predictions.csv"
            status("generating "+arm)
            start=monotonic()
            predict(SimpleNamespace(dtype="auto",adapter=adapter,kit=kit,split="holdout",prompt=arm,output=dst,max_new_tokens=128),
                    rows=rows,render_prompt=render)
            state["seconds"][arm]=monotonic()-start
            scores=audit_predictions(kit,"holdout",dst)
            state["metrics"][arm]=scores
            write_json(dst.with_name("metrics.json"),scores)
            status(f"scored {arm} {scores['all']['correct']}/300, multiply-subtract {scores['templates']['DD * DD - DD']['correct']}/50")
        if adapter_hashes(adapter)!=HASHES:raise RuntimeError("Adapter changed during inference")
        status("complete")
    except Exception as exc:
        state["error"]=repr(exc);status("failed");raise


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
