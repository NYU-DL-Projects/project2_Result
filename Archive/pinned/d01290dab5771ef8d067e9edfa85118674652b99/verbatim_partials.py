"""T49: collect on training rows, imitate complete model outputs, then continue GRPO."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import gc
from hashlib import sha256
import json
from pathlib import Path
import random
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from clean_trace_filter import HARD, format_only_non_hard, format_only_partial_products
from group_recipes import GROUP_NAMES, TEMPLATES, allocate_run, prompt_for, recipe, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, write_json
from reward import parse_answer

PARENT = "12-04-23-31_C_sft-grpo-T48-fromT35-chain"
T35 = "12-04-04-16_D_grpo-reward-sampling-T35-fromT21-reference"
T35_DRAWS = "4a9662168b2a2c44337333db87529eb3799ccce864a9b382377fbff6a7fab6fc"
SETTINGS = recipe("T49")
STEPS = (100, 200, 300)


def skeleton(expression, mode):
    a, b, c = HARD.fullmatch(expression).groups()
    if mode == "left":
        a, b = b, a
    first, second = b[0] + "0", b[1]
    if mode == "ones":
        first, second = second, first
    return (f"Calculate {expression} by partial products. Copy both left sides exactly and replace "
            f"the blanks with numbers. Use just these five lines:\n{a} * {first} = ___\n"
            f"{a} * {second} = ___\n___ + ___ = ___\n___ - {c} = ___\nFINAL: ___")


def accepted(row, text):
    if parse_answer(text) != int(row["answer"]):
        return False
    if HARD.fullmatch(row["expression"]):
        return format_only_partial_products(row, text)
    return format_only_non_hard(row, text)


def nonhard_examples(rows, groups):
    """Only read the training ID and verbatim completion from archived group records."""
    rows = {r["id"]:r for r in rows}
    found = defaultdict(dict)
    for group in groups:
        key = group["train_id"]
        row = rows[key]
        template = template_of(row["expression"])
        if template == TEMPLATES[-1] or key in found[template]:
            continue
        for draw in group["draws"]:
            text = draw["completion"]
            if accepted(row, text):
                found[template][key] = dict(id=key, completion=text, source=T35)
                break
    rng = random.Random(SEED)
    return [found[t][k] for t in TEMPLATES[:-1] for k in rng.sample(sorted(found[t]),160)]


def select_checkpoint(metrics):
    return max(STEPS, key=lambda step: (metrics[str(step)]["all"]["correct"],
                    metrics[str(step)]["templates"][TEMPLATES[-1]]["correct"],-step))


def collect(rows, adapter, folder, progress):
    import torch
    from transformers import GenerationConfig, set_seed
    from peft import PeftModel
    from group_model import load_model
    base, tok = load_model()
    model = PeftModel.from_pretrained(base,str(adapter)).eval()
    model.requires_grad_(False)
    rows = {r["id"]:r for r in rows if HARD.fullmatch(r["expression"])}
    if len(rows)!=250:
        raise ValueError("Expected 250 eligible multiply–subtract questions")
    cfg = GenerationConfig(max_new_tokens=128,do_sample=True,temperature=0.9,top_k=0,top_p=1.0,
                           eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)
    found={}
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"candidates.jsonl").open("x") as stream:
        for round_no,mode in enumerate(("right","left","right","ones")):
            todo=sorted(set(rows)-set(found))
            if len(found)>=210:
                break
            set_seed(4900+round_no)
            for start in range(0,len(todo),8):
                batch=todo[start:start+8]
                prompts=[tok.apply_chat_template([{"role":"user","content":skeleton(rows[k]["expression"],mode)}],
                             tokenize=False,add_generation_prompt=True) for k in batch for _ in range(8)]
                inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    out=model.generate(**inputs,generation_config=cfg,use_cache=True)
                texts=tok.batch_decode(out[:,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
                for i,text in enumerate(texts):
                    key=batch[i//8]
                    item=dict(id=key,round=round_no,mode=mode,draw=i%8,completion=text)
                    stream.write(json.dumps(item,ensure_ascii=False)+"\n")
                    if key not in found and accepted(rows[key],text):
                        found[key]=item
                if start%64==0:
                    stream.flush()
                    progress(f"collecting round {round_no+1}",covered=len(found),round_rows=min(start+8,len(todo)))
            progress(f"finished collection round {round_no+1}",covered=len(found))
    if len(found)<64:
        raise RuntimeError(f"Only {len(found)}/250 training IDs passed the predeclared coverage gate of 64")
    rng=random.Random(SEED)
    return [found[k] for k in rng.sample(sorted(found),min(210,len(found)))]


def train(stage, rows, examples, source, out, logs):
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from group_model import build_adapter, grpo_trainer, load_model, save_adapter, sft_batch, sft_example
    set_seed(SEED)
    base,tok=load_model()
    model,count=build_adapter(base,SETTINGS,source)
    model.config.use_cache=False
    logs.mkdir(parents=True,exist_ok=True)
    write_json(logs/"initialization.json",dict(source=str(source),hashes=adapter_hashes(source),trainable=count))
    class History(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            with (logdir/"history.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=state.global_step,**(logs or {})))+"\n")
        def on_step_end(self,args,state,control,**kwargs):
            if stage=="grpo" and state.global_step in STEPS:
                save_adapter(model,tok,out/f"step-{state.global_step:04d}")
    logdir=logs
    common=dict(common_args(),output_dir="/content/t49-trainer")
    if stage=="sft":
        lookup={r["id"]:r for r in rows}
        items=[sft_example(tok,prompt_for(lookup[e["id"]]["expression"],SETTINGS.prompt),e["completion"]) for e in examples]
        trainer=Trainer(model=model,args=TrainingArguments(**common,num_train_epochs=1,
                per_device_train_batch_size=8,learning_rate=2.5e-5,optim="adamw_torch",remove_unused_columns=False),
                train_dataset=items,data_collator=partial(sft_batch,pad_id=tok.pad_token_id),callbacks=[History()])
    else:
        trainer,tracker=grpo_trainer(model,tok,rows,SETTINGS,common,[History()],step_arm="chain-structure",order_seed=SEED)
    trainer.train()
    if stage=="sft":
        save_adapter(model,tok,out)
    else:
        if trainer.state.global_step!=STEPS[-1] or len(tracker.records)!=STEPS[-1]*SETTINGS.prompts_per_step:
            raise RuntimeError("GRPO update or group count mismatch")
        write_json(logs/"groups.json",tracker.records)
    return trainer.state.global_step


def run(kit):
    import torch
    import baseline
    from huggingface_hub import snapshot_download
    from group_model import predict
    if torch.cuda.device_count()!=1 or "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("T49 requires one NVIDIA L4")
    root=drive_results()
    src=json.loads((root/"configs"/PARENT/"run.json").read_bytes())
    if src["run_id"]!=PARENT or src["stage"]!="completed both arms":
        raise ValueError("Expected completed T48")
    parent=root/"checkpoints"/PARENT/"structure/step-0150"
    hashes=adapter_hashes(parent)
    if list((root/"configs").glob("*_C_sft-grpo-T49-fromT48-verbatim/run.json")):
        raise FileExistsError("Existing T49 run; inspect its persisted stage before restarting")
    baseline.MODEL=snapshot_download(baseline.MODEL,revision=BASE_REVISION,allow_patterns=["*.safetensors","*.json","merges.txt"])
    cfg=allocate_run(root/"configs",GROUP_NAMES["C"],"T49","T48",notebook_feature="verbatim")
    runid=cfg.name
    cp=root/"checkpoints"/runid
    evidence=root/"evaluations/train"/runid
    state=dict(run_id=runid,task="T49",from_task="T48",owner="H.W.",seed=SEED,source_run=PARENT,
               parent_checkpoint="structure/step-0150",parent_hashes=hashes,settings=asdict(SETTINGS),
               base_revision=BASE_REVISION,gpu=torch.cuda.get_device_name(),metrics={},holdout_candidates={})
    def status(stage,**fields):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
        write_json(cfg/"run.json",state)
        print(runid,stage,fields,flush=True)
    def release():
        gc.collect()
        torch.cuda.empty_cache()
    def evaluate(split, label, adapter):
        status(f"evaluating {split} {label}")
        path=root/"evaluations"/split/runid/label/"predictions.csv"
        predict(SimpleNamespace(dtype="auto",kit=kit,adapter=adapter,split=split,prompt=SETTINGS.prompt,
                                output=path,max_new_tokens=128))
        release()
        metrics=audit_predictions(kit,split,path)
        write_json(path.with_name("metrics.json"),metrics)
        return metrics
    try:
        train_rows=read_rows(kit/"train.csv")
        ids=training_pool(train_rows,SETTINGS.prompt)
        assert len(ids)==1500
        valid=set(ids)
        rows=[r for r in train_rows if r["id"] in valid]
        write_json(cfg/"training_ids.json",ids)
        evidence.mkdir(parents=True,exist_ok=True)
        archive=root/"logs"/T35/"grpo/groups.jsonl"
        if sha256(archive.read_bytes()).hexdigest()!=T35_DRAWS:
            raise ValueError("Original T35 training draw checksum mismatch")
        with archive.open() as stream:
            examples=nonhard_examples(rows,(json.loads(line) for line in stream))
        status("collecting training-only partial products",nonhard_examples=len(examples))
        hard=collect(rows,parent,evidence,status)
        release()
        examples+=hard
        random.Random(SEED).shuffle(examples)
        assert len(set(e["id"] for e in examples))==len(examples)
        write_json(evidence/"examples.json",examples)
        status("training SFT",hard_examples=len(hard),supervised_examples=len(examples))
        state["sft_steps"]=train("sft",rows,examples,parent,cp/"sft",root/"logs"/runid/"sft")
        release()
        state["metrics"]["sft"]={}
        for split in ("holdout","validation"):
            state["metrics"]["sft"][split]=evaluate(split,"sft",cp/"sft")
        if state["metrics"]["sft"]["validation"]["all"]["correct"]>=297:
            status("paused at validation reporting trigger")
            return
        status("training GRPO")
        state["grpo_steps"]=train("grpo",rows,None,cp/"sft",cp/"grpo",root/"logs"/runid/"grpo")
        release()
        for s in STEPS:
            label=f"step-{s:04d}"
            state["holdout_candidates"][str(s)]=evaluate("holdout",label,cp/"grpo"/label)
        step=select_checkpoint(state["holdout_candidates"])
        label=f"step-{step:04d}"
        state["selected_step"]=step
        state["metrics"]["grpo"]=dict(holdout=state["holdout_candidates"][str(step)])
        state["metrics"]["grpo"]["validation"]=evaluate("validation",label,cp/"grpo"/label)
        correct=state["metrics"]["grpo"]["validation"]["all"]["correct"]
        status("paused at validation reporting trigger" if correct>=297 else "complete")
    except Exception as exc:
        status("failed",error=repr(exc))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kit",type=Path)
    run(parser.parse_args().kit)
