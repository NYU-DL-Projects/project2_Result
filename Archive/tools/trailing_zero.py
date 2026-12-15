"""Q22: frozen T67 generation on the training questions shared by T76 and Q21."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from group_recipes import allocate_run
from group_workflow import drive_results, read_rows, split_rows, write_json
from place_value import score_draws
from soft_gate_pilot import BASE_REVISION, adapter_hashes
from split_trial import ARM, PARENT, SOURCE, T66, WEIGHT, eligible_questions

PROMPT = ("Calculate {expression}. Use equations only. For the tens multiplication, write the tens "
          "value with its trailing zero. Multiply by the ones digit separately. Add the two products, "
          "then subtract. End with FINAL: and your answer.")
SEED = 119


def run(kit, prior_file):
    import baseline
    import torch
    from group_model import completion_length, load_model
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Q22 requires a single NVIDIA L4")
    previous = json.loads(prior_file.read_bytes())
    root = drive_results()
    source = root/"checkpoints"/PARENT/SOURCE
    hashes = adapter_hashes(source)
    cfg = root/"configs"
    parent = json.loads((cfg/PARENT/"run.json").read_bytes())
    if hashes != parent["fit"][ARM]["hashes"] or hashes["adapter_model.safetensors"] != WEIGHT:
        raise ValueError("Unexpected T67 checkpoint")
    exclusions = json.loads((cfg/T66/"questions.json").read_bytes())["excluded"]
    rows = eligible_questions(read_rows(kit/"train.csv"), exclusions)
    ids = [r["id"] for r in rows]
    labels = {r["expression"]: int(r["answer"]) for r in rows}
    past = set(previous["expressions"])
    if previous["parent"] != PARENT or previous["weight_sha256"] != WEIGHT or previous["passed"] or len(past)>=30:
        raise ValueError("Saved-draw gate or parent differs")
    if len(labels)!=248 or len(ids)!=248 or not past.issubset(labels):
        raise ValueError("Training question set differs")
    for prior_run in previous["sources"]:
        if ids != json.loads((cfg/prior_run/"questions.json").read_bytes())["train"]:
            raise ValueError("Training order differs from the saved draws")
    if any(r["expression"] in labels for split in ("holdout","validation") for r in split_rows(kit,split)):
        raise ValueError("Collection overlaps a reserved split")
    if any(cfg.glob("*_D_grpo-reward-sampling-Q22-fromT67-trailing-zero*/run.json")):
        raise FileExistsError("Q22 already exists on Drive")
    dest = allocate_run(cfg,"D_grpo-reward-sampling","Q22","T67",notebook_feature="trailing-zero")
    rid = dest.name
    Path("/content/trailing-zero-id.txt").write_text(rid)
    output = root/"evaluations/train"/rid
    output.mkdir(parents=True,exist_ok=False)
    write_json(dest/"questions.json",dict(train=ids,excluded=sorted(exclusions)))
    state=dict(run_id=rid, parent=PARENT, source=SOURCE, source_hashes=hashes, gpu=torch.cuda.get_device_name(),
               base_revision=BASE_REVISION,prompt=PROMPT,seed=SEED,temperature=1.0,draws=8,max_new_tokens=128,
               prior_expressions=sorted(past),threshold=30,fit={},selected="parent",metrics={"validation":{},"holdout":{}})
    def report(stage, **fields):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
        write_json(dest/"run.json",state)
        print(rid,stage,state.get("completed_expressions",0),flush=True)
    try:
        report("loading frozen adapter")
        baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,
                                           allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        base,tok = load_model()
        tok.padding_side = "left"
        model = PeftModel.from_pretrained(base,str(source),is_trainable=False).eval()
        model.requires_grad_(False)
        ends = model.generation_config.eos_token_id
        eos = set(ends if isinstance(ends,list) else [ends])
        generation = GenerationConfig(max_new_tokens=128,do_sample=True,num_return_sequences=8,temperature=1.0,
                                      top_p=1.0,top_k=None,repetition_penalty=1.0,eos_token_id=ends,pad_token_id=tok.pad_token_id)
        set_seed(SEED)
        records = []
        with (output/"trailing-zero.jsonl").open("x") as stream:
            for start in range(0,len(rows),8):
                batch = rows[start:start+8]
                prompts = [tok.apply_chat_template([dict(role="user",content=PROMPT.format(expression=r["expression"]))],
                                                   tokenize=False,add_generation_prompt=True) for r in batch]
                inputs = tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
                with torch.inference_mode():
                    tokens = model.generate(**inputs,generation_config=generation,use_cache=True)[:, inputs.input_ids.shape[1]:]
                texts = tok.batch_decode(tokens,skip_special_tokens=True)
                for j,(text,seq) in enumerate(zip(texts,tokens.tolist(),strict=True)):
                    length,ended=completion_length(seq,eos)
                    row=dict(expression=batch[j//8]["expression"],draw=j%8,completion=text,tokens=length,finished=ended)
                    records.append(row)
                    stream.write(json.dumps(row)+"\n")
                stream.flush()
                if start%48==0:
                    report("sampling trailing-zero",completed_expressions=start+len(batch))
        if Counter((r["expression"],r["draw"]) for r in records) != Counter((q,i) for q in labels for i in range(8)):
            raise ValueError("Incomplete draws")
        scored=score_draws(records,labels)
        current=set(scored["distinct"])
        union=sorted(past|current)
        gate=dict(distinct=len(union),expressions=union,new=len(current-past),overlap=len(current&past),passed=len(union)>=30)
        if adapter_hashes(source)!=hashes:
            raise RuntimeError("Frozen source changed")
        report("complete",completed_expressions=248,scoring=scored,gate=gate)
    except Exception as error:
        report("failed",error=repr(error))
        raise


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]),Path("/content/q22-saved.json"))
