"""T78 matched SFT from T67. All intermediate numeric text comes from frozen-parent drafts."""
from collections import Counter
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace
from group_recipes import allocate_run, recipe, template_of
from group_workflow import read_rows, split_rows, drive_results, write_json
from partial_pilot import evaluate_records
from staged_rollouts import conversation
from split_trial import PARENT, ARM, SOURCE, WEIGHT, T66, eligible_questions
from soft_gate_pilot import HARD, BASE_REVISION, adapter_hashes
from structured_sft_loss import (WEIGHTS, NEWLINE_WEIGHT, make_example, candidate_ids,
                                 working_prefix, decision_sites, objective)

SEED=42
EPOCHS=2
LR=1.5e-5
BATCH=8
FEATURE="reuse-repeat"


def messages(expression, template=None):
    return conversation(expression, [], "onepass")


def fit_arm(arm,rows,source,target,log,report):
    import torch
    from group_model import load_model,build_adapter,save_adapter
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed, get_linear_schedule_with_warmup
    set_seed(SEED)
    base,tok=load_model("bf16")
    student,count=build_adapter(base,recipe("T35"),source)
    if count!=549888:raise ValueError("Unexpected trainable parameter count")
    student.train()
    student.config.use_cache=False
    frozen_base,_=load_model("bf16")
    frozen=PeftModel.from_pretrained(frozen_base,str(source),is_trainable=False).eval()
    frozen.requires_grad_(False)
    def make_prompt(expression):
        text = tok.apply_chat_template(messages(expression), tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False).input_ids

    sampling = GenerationConfig(max_new_tokens=128, do_sample=True, temperature=1.0, top_p=1.0,
                                top_k=None, repetition_penalty=1.0, eos_token_id=frozen.generation_config.eos_token_id,
                                pad_token_id=tok.pad_token_id)

    suffixes=set()
    for answer in {r["answer"] for r in rows}:
        x=make_example(tok,[tok.eos_token_id],"",answer,rows[0]["expression"])
        suffixes.update(k[len("break:"):] for _,k in x["newline"])
    classes=candidate_ids(tok,suffixes)
    params=[p for p in student.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0)
    steps=EPOCHS*((len(rows)+BATCH-1)//BATCH)
    scheduler=get_linear_schedule_with_warmup(opt,0,steps)
    total=Counter()
    step=0
    rng=Random(SEED)
    with log.open("x") as stream:
        for epoch in range(EPOCHS):
            order=list(rows);rng.shuffle(order)
            for start in range(0,len(order),BATCH):
                batch=order[start:start+BATCH]
                prompts=[make_prompt(r["expression"]) for r in batch]
                inputs=tok.pad({"input_ids":prompts},padding=True,return_tensors="pt").to(frozen.device)
                # Keep the parent draws independent of gradients or random state in each arm.
                with torch.random.fork_rng(devices=[frozen.device]), torch.inference_mode():
                    torch.cuda.manual_seed(SEED + step)
                    result=frozen.generate(**inputs,generation_config=sampling,use_cache=True)
                drafts=tok.batch_decode(result[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
                xs=[make_example(tok,prefix,draft,r["answer"],r["expression"]) for prefix,draft,r in zip(prompts,drafts,batch)]
                size=max(len(x["ids"]) for x in xs)
                ids=torch.tensor([x["ids"]+[tok.pad_token_id]*(size-len(x["ids"])) for x in xs],device=student.device)
                mask=torch.tensor([[1]*len(x["ids"])+[0]*(size-len(x["ids"])) for x in xs],device=student.device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=student(input_ids=ids,attention_mask=mask,use_cache=False).logits
                    loss=objective(logits,xs,classes,arm)
                if not torch.isfinite(loss):raise ValueError("Nonfinite SFT loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                opt.step();scheduler.step();step+=1
                sites={k:sum(len(x[k]) for x in xs) for k in ("structure","reuse","repeat","newline")}
                total.update(sites)
                from hashlib import sha256
                fingerprint=sha256(json.dumps([x["ids"] for x in xs]).encode()).hexdigest()
                stream.write(json.dumps(dict(step=step,questions=[r["id"] for r in batch],context_sha256=fingerprint,
                                             loss=loss.item(),sites=sites))+"\n")
                stream.flush()
                del logits,loss,result
                if step%10==0:report(arm+" training",step=step)
    if step!=steps:raise ValueError("Incomplete SFT budget")
    save_adapter(student,tok,target)
    return dict(steps=steps,parameters=count,eligible_sites=dict(total),hashes=adapter_hashes(target))


def run(kit):
    import torch,baseline
    import group_model
    from huggingface_hub import snapshot_download
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA L4":
        raise RuntimeError("Select a single Colab L4")
    model_path=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,
                                 allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
    baseline.MODEL=group_model.MODEL=model_path
    root=drive_results();cfg=root/"configs"
    source=root/"checkpoints"/PARENT/SOURCE
    parent=json.loads((cfg/PARENT/"run.json").read_bytes())
    hashes=adapter_hashes(source)
    if parent["stage"]!="complete" or hashes!=parent["fit"][ARM]["hashes"] or hashes["adapter_model.safetensors"]!=WEIGHT:
        raise ValueError("Unexpected T67 checkpoint")
    old=json.loads((cfg/T66/"questions.json").read_bytes())
    rows=eligible_questions(read_rows(kit/"train.csv"),old["excluded"])
    held=[r for r in split_rows(kit,"holdout") if template_of(r["expression"])==HARD]
    if [r["id"] for r in held]!=old["probe"] or {r["expression"] for r in rows}&{r["expression"] for split in ("holdout","validation") for r in split_rows(kit,split)}:
        raise ValueError("Question split mismatch")
    if any(cfg.glob("*_C_sft-grpo-T78-fromT67-reuse-repeat*/run.json")):
        raise FileExistsError("Inspect the existing T78 run")
    dest=allocate_run(cfg,"C_sft-grpo","T78","T67",notebook_feature=FEATURE)
    rid=dest.name
    log=root/"logs"/rid;log.mkdir(parents=True,exist_ok=False)
    write_json(dest/"questions.json",dict(train=[r["id"] for r in rows],holdout=old["probe"],excluded=old["excluded"]))
    s=dict(run_id=rid,parent=PARENT,source=SOURCE,source_hashes=hashes,base_revision=BASE_REVISION,
           gpu=torch.cuda.get_device_name(),seed=SEED,context_sampling=dict(temperature=1.0,top_p=1.0,top_k=None,max_new_tokens=128),epochs=EPOCHS,batch=BATCH,lr=LR,auxiliary_weights=WEIGHTS,
           newline_weight=NEWLINE_WEIGHT,prompt=messages("{expression}")[0]["content"],fit={},holdout={})
    def report(stage,**kwargs):
        s.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**kwargs)
        write_json(dest/"run.json",s);print(rid,stage,kwargs,flush=True)
    try:
        reference_order=None
        for arm in ("parent",*WEIGHTS):
            path=source if arm=="parent" else root/"checkpoints"/rid/arm/"adapter"
            if arm!="parent":
                if adapter_hashes(source)!=hashes:raise RuntimeError("Source changed")
                report(arm+" training",step=0)
                log_path=log/(arm+".jsonl")
                s["fit"][arm]=fit_arm(arm,rows,source,path,log_path,report)
                order=[(x["questions"],x["context_sha256"]) for x in map(json.loads,log_path.read_bytes().splitlines())]
                if reference_order is not None and reference_order!=order:raise RuntimeError("Matched contexts differ")
                reference_order=order
                gc.collect();torch.cuda.empty_cache()
            report("greedy "+arm)
            out=root/"evaluations/holdout"/rid/arm/"predictions.csv"
            group_model.predict(SimpleNamespace(dtype="bf16",kit=kit,adapter=path,split="holdout",prompt="standard",
                                                output=out,max_new_tokens=128),rows=held,render_prompt=messages)
            preds=[json.loads(l) for l in out.with_suffix(".jsonl").read_bytes().splitlines()]
            metrics=evaluate_records(held,preds)
            for k in ("useful_reuse","duplicate_equation"):metrics[k]=0
            for r,o in zip(held,preds):
                _,reuse,dup=decision_sites(working_prefix(o["completion"]),r["expression"])
                metrics["useful_reuse"]+=bool(reuse);metrics["duplicate_equation"]+=bool(dup)
            s["holdout"][arm]=metrics
        if adapter_hashes(source)!=hashes:raise RuntimeError("Source changed")
        report("complete")
    except Exception as e:
        report("failed",error=repr(e));raise


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
