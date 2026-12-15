"""Matched split/direct SFT on the Q24 training pairs followed by ordinary greedy decoding."""
from collections import Counter
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
from types import SimpleNamespace

from group_recipes import allocate_run, recipe, template_of
from group_workflow import drive_results, read_rows, split_rows, write_json
from place_value import linked_styles
from reward import INVALID, parse_answer
from soft_gate_pilot import adapter_hashes, BASE_REVISION, HARD
from split_trial import PARENT, SOURCE, T66, WEIGHT
from staged_rollouts import conversation

DATA_RUN = "12-06-19-57_D_grpo-reward-sampling-Q24-fromT67-first-suffix"
PAIRS_SHA = "8c43166fda7aac17e7848f90243554f8c61334a1849aaac0218d13ab6caeb200"
CORRECTED_DATA = "12-06-21-59_D_grpo-reward-sampling-Q24-fromT67-first-suffix-relaxed-q21"
CORRECTED_PAIRS_SHA = "3f72eb7088e4f6a70ea316e311a724440dbfba6fa22be903a296972118c10a61"
CORRECTED_BASELINE = "12-06-22-13_D_grpo-reward-sampling-Q24-fromT67-first-suffix-free-q21"
CORRECTED_PROMPT_SHA = "f58f0c60ca1389d6c054a14c22a758c23df51788e12a5efa54e4c8320378c45e"
ARMS = ("direct", "split")

def messages(expression, template=None):
    return conversation(expression, [], "onepass")

def masked_example(tok, expression, completion, gold, render_prompt=messages):
    marker = re.search(r"(?im)^[ \t]*FINAL:\s*[+-]?\d+\s*\Z",completion)
    if not marker or parse_answer(completion) != gold:
        raise ValueError("Expected a verbatim final-correct trace")
    prompt = tok.apply_chat_template(render_prompt(expression),tokenize=False,add_generation_prompt=True)
    prefix = tok(prompt,add_special_tokens=False).input_ids
    response = tok(completion,add_special_tokens=False,return_offsets_mapping=True)
    labels = []
    for token,(start,end) in zip(response.input_ids,response.offset_mapping,strict=True):
        chunk = completion[start:end]
        syntax = bool(chunk.strip(" \t")) and all(c in " \t\r\n*/+×−-=()" for c in chunk)
        labels.append(token if start>=marker.start() or syntax else -100)
        if start<marker.start() and any(c.isdigit() for c in chunk) and labels[-1]!=-100:
            raise ValueError("Supervised an intermediate digit")
    return dict(input_ids=prefix+response.input_ids+[tok.eos_token_id],
                labels=[-100]*len(prefix)+labels+[tok.eos_token_id])

def fit(arm, source, target, pairs, gold, log, render_prompt=messages):
    import torch
    from transformers import set_seed, get_linear_schedule_with_warmup
    from group_model import build_adapter, load_model, save_adapter, sft_batch
    set_seed(42)
    base,tok = load_model("bf16")
    model,count = build_adapter(base,recipe("T79"),source)
    model.train()
    model.config.use_cache=False
    data={p["expression"]:masked_example(tok,p["expression"],p[arm]["completion"],gold[p["expression"]],render_prompt) for p in pairs}
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1.5e-5,weight_decay=0)
    steps=2*math.ceil(len(data)/8)
    schedule=get_linear_schedule_with_warmup(opt,0,steps)
    rng=Random(42)
    step=0
    with log.open("x") as stream:
        for epoch in range(2):
            order=list(data);rng.shuffle(order)
            for i in range(0,len(order),8):
                batch=order[i:i+8]
                tensors={k:v.to(model.device) for k,v in sft_batch([data[q] for q in batch],tok.pad_token_id).items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=model(**tensors,use_cache=False).loss
                if not torch.isfinite(loss):raise ValueError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                opt.step();schedule.step();step+=1
                stream.write(json.dumps(dict(step=step,questions=batch,loss=loss.item(),supervised=int((tensors["labels"]!=-100).sum())))+"\n")
    if step!=steps:raise RuntimeError("Incomplete matched run")
    save_adapter(model,tok,target)
    return dict(steps=steps,parameters=count,hashes=adapter_hashes(target))

def score(rows,records):
    if len(rows)!=50 or [r["id"] for r in rows]!=[r["id"] for r in records]:
        raise ValueError("Holdout ordering changed")
    counts=Counter(dict.fromkeys(("exact","linked","linked_correct","both","invalid","capped"),0))
    for q,r in zip(rows,records,strict=True):
        pred=parse_answer(r["completion"]); exact=pred==int(q["answer"])
        if pred!=r["prediction"]:raise ValueError("Inconsistent final parser")
        progress=set()
        linked=bool(linked_styles(q["expression"],r["completion"],progress=progress))
        counts.update(exact=exact,linked=linked,linked_correct=exact and linked,both="both" in progress,
                      invalid=pred==INVALID,capped=not r["finished"])
    return dict(counts)

def score_by_type(rows, records):
    if len(rows) != 300 or [r["id"] for r in rows] != [r["id"] for r in records]:
        raise ValueError("Expected the full ordered development panel")
    groups = {}
    for kind in sorted({template_of(q["expression"]) for q in rows}):
        qs, rs = zip(*[(q, r) for q, r in zip(rows, records, strict=True) if template_of(q["expression"]) == kind])
        groups[kind] = score(qs, rs)
    return groups

def run(kit, corrected=False):
    import torch,baseline,group_model
    from huggingface_hub import snapshot_download
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA L4":raise RuntimeError("Requires L4")
    root=drive_results();cfg=root/"configs";source=root/"checkpoints"/PARENT/SOURCE
    data_run = CORRECTED_DATA if corrected else DATA_RUN
    pairs_sha = CORRECTED_PAIRS_SHA if corrected else PAIRS_SHA
    saved=json.loads((cfg/data_run/"run.json").read_bytes())
    hashes=adapter_hashes(source)
    raw=(root/"evaluations/train"/data_run/"pairs.json").read_bytes()
    if sha256(raw).hexdigest()!=pairs_sha or saved["stage"]!="complete" or saved["matched"]<1:
        raise ValueError("Expected the verified nonempty pair manifest")
    if not corrected and (not saved["gate_passed"] or saved["matched"]<30):
        raise ValueError("Q24 training pair manifest or gate changed")
    if saved["source_hashes"]!=hashes or hashes["adapter_model.safetensors"]!=WEIGHT:raise ValueError("Unexpected T67 parent")
    pairs=json.loads(raw);qs=[p["expression"] for p in pairs]
    if len(set(qs))!=len(qs) or len(qs)!=saved["matched"]:raise ValueError("Incomplete pairs")
    valid_ids=set(json.loads((cfg/data_run/"questions.json").read_bytes())["train"])
    train={r["expression"]:r for r in read_rows(kit/"train.csv") if r["id"] in valid_ids}
    gold={q:int(train[q]["answer"]) for q in qs}
    if set(qs)&{r["expression"] for split in ("holdout","validation") for r in split_rows(kit,split)}:raise ValueError("Training overlap")
    render_prompt = messages
    held = split_rows(kit, "holdout")
    suffix = "-corrected" if corrected else ""
    details = {}
    if corrected:
        ref = json.loads((cfg / CORRECTED_BASELINE / "run.json").read_bytes())
        text = saved["prompt"]
        if ref["stage"] != "complete" or ref["training_draws"] != data_run or ref["source_hashes"] != hashes:
            raise ValueError("Frozen reference differs from trace collection")
        if ref["prompt"] != text or sha256(text.encode()).hexdigest() != CORRECTED_PROMPT_SHA or text.count("{expression}") != 1:
            raise ValueError("Expected the verbatim final corrected Q21 prompt")
        if len(qs) != 16 or any(p["direct"]["source"] != "this run" for p in pairs):
            raise ValueError("Expected 16 corrected-prompt pairs from the same run")
        def render_prompt(expression, template=None):
            return [{"role": "user", "content": text.replace("{expression}", expression)}]
        parent_recipe = json.loads((cfg / REFERENCE_PANEL / "run.json").read_bytes())
        if parent_recipe["source_hashes"] != hashes:
            raise ValueError("Frozen reference panel source differs")
        details = dict(frozen_baseline=CORRECTED_BASELINE, parent_prompt=parent_recipe["prompts"]["original"],
                       original_pair_gate_waived=True, do_sample=False, num_beams=1, max_new_tokens=128)
        expected_ids = json.loads((cfg / CORRECTED_BASELINE / "questions.json").read_bytes())["holdout"]
    else:
        held = [r for r in held if template_of(r["expression"]) == HARD]
        expected_ids = json.loads((cfg / T66 / "questions.json").read_bytes())["probe"]
    if [r["id"] for r in held] != expected_ids:
        raise ValueError("Holdout mismatch")
    baseline.MODEL=group_model.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
    if any(cfg.glob(f"*_C_sft-grpo-T79-fromT67-split-direct{suffix}/run.json")):raise FileExistsError("Inspect existing T79")
    dst=allocate_run(cfg,"C_sft-grpo","T79","T67",notebook_feature="split-direct",description=suffix.lstrip("-"))
    rid=dst.name;logs=root/"logs"/rid;logs.mkdir(parents=True,exist_ok=False)
    write_json(dst/"questions.json",dict(train=[train[q]["id"] for q in qs],holdout=[r["id"] for r in held]))
    state=dict(run_id=rid,parent=PARENT,source=SOURCE,source_hashes=hashes,data_run=data_run,pairs_sha256=pairs_sha,
               gpu=torch.cuda.get_device_name(),base_revision=BASE_REVISION,lr=1.5e-5,batch=8,epochs=2,
               seed=42,train=len(qs),holdout_questions=len(held),prompt=render_prompt("{expression}"),fit={},holdout={},**details)
    def report(stage,**info):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**info)
        write_json(dst/"run.json",state);print(rid,stage,flush=True)
    try:
        for arm in (ARMS if corrected else ("parent",*ARMS)):
            adapter=source if arm=="parent" else root/"checkpoints"/rid/arm/"adapter"
            if arm!="parent":
                if adapter_hashes(source)!=hashes:raise RuntimeError("Source changed")
                report("training "+arm)
                state["fit"][arm]=fit(arm,source,adapter,pairs,gold,logs/(arm+".jsonl"),render_prompt)
            gc.collect();torch.cuda.empty_cache()
            report("greedy "+arm)
            out=root/"evaluations/holdout"/rid/arm/"predictions.csv"
            group_model.predict(SimpleNamespace(dtype="bf16",kit=kit,adapter=adapter,split="holdout",prompt="standard",
                                output=out,max_new_tokens=128),rows=held,render_prompt=render_prompt)
            scorer = score_by_type if corrected else score
            state["holdout"][arm]=scorer(held,[json.loads(x) for x in out.with_suffix(".jsonl").read_bytes().splitlines()])
        if adapter_hashes(source)!=hashes:raise RuntimeError("Source changed")
        report("complete")
    except Exception as e:
        report("failed",error=repr(e));raise


TRAINED_RUN = "12-06-20-09_C_sft-grpo-T79-fromT67-split-direct"
REFERENCE_PANEL = "12-06-21-02_D_grpo-reward-sampling-Q24-fromT67-first-suffix-free-prompts"

def run_transfer(kit):
    """Replay the parent and both existing T79 endpoints on the full development split."""
    import baseline, group_model, torch
    from huggingface_hub import snapshot_download
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Requires the experiment L4")
    root = drive_results()
    cfg = root / "configs"
    trained = json.loads((cfg / TRAINED_RUN / "run.json").read_bytes())
    prompt = messages("{expression}")
    if (trained["stage"], trained["parent"], trained["source"], trained["prompt"], trained["pairs_sha256"]) != (
        "complete", PARENT, SOURCE, prompt, PAIRS_SHA
    ):
        raise ValueError("T79 source or training prompt differs")
    weights = root / "checkpoints"
    paths = {"parent": weights / PARENT / SOURCE, **{a: weights / TRAINED_RUN / a / "adapter" for a in ARMS}}
    expected = {"parent": trained["source_hashes"], **{a: trained["fit"][a]["hashes"] for a in ARMS}}
    if expected["parent"]["adapter_model.safetensors"] != WEIGHT:
        raise ValueError("Unexpected T67 step 60")
    if any(adapter_hashes(path) != expected[arm] for arm, path in paths.items()):
        raise ValueError("Checkpoint checksum mismatch")
    rows = split_rows(kit, "holdout")
    ids = [r["id"] for r in rows]
    prior_ids = json.loads((cfg / REFERENCE_PANEL / "questions.json").read_bytes())["holdout"]
    training = json.loads((cfg / TRAINED_RUN / "questions.json").read_bytes())
    pairs = json.loads((root / "evaluations" / "train" / DATA_RUN / "pairs.json").read_bytes())
    if ids != prior_ids or len(set(ids)) != 300 or set(ids) & set(training["train"]):
        raise ValueError("Unexpected development panel or ID overlap")
    if len(pairs) != 49 or {p["expression"] for p in pairs} & {r["expression"] for r in rows}:
        raise ValueError("Unexpected training expressions or holdout overlap")
    if any(cfg.glob("*_C_sft-grpo-T79-fromT67-split-direct-transfer/run.json")):
        raise FileExistsError("Inspect existing T79 transfer replay before restarting")
    dst = allocate_run(cfg, "C_sft-grpo", "T79", "T67", notebook_feature="split-direct", description="transfer")
    write_json(dst / "questions.json", {"holdout": ids})
    state = dict(run_id=dst.name, trained_run=TRAINED_RUN, parent=PARENT, source=SOURCE, weights=expected,
                 prompt=prompt, gpu=torch.cuda.get_device_name(), base_revision=BASE_REVISION,
                 reference_panel=REFERENCE_PANEL, split="holdout", do_sample=False, num_beams=1,
                 max_new_tokens=128, holdout={}, files={})
    def report(stage):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(dst / "run.json", state)
        print(dst.name, stage, flush=True)
    try:
        report("loading")
        group_model.MODEL = baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        for arm, path in paths.items():
            gc.collect()
            torch.cuda.empty_cache()
            report("greedy " + arm)
            output = root / "evaluations" / "holdout" / dst.name / arm / "predictions.csv"
            args = SimpleNamespace(dtype="bf16", kit=kit, adapter=path, split="holdout", prompt="q21_onepass",
                                   max_new_tokens=128, output=output)
            group_model.predict(args, rows=rows, render_prompt=messages)
            records = [json.loads(line) for line in output.with_suffix(".jsonl").read_bytes().splitlines()]
            if [r["id"] for r in records] != ids:
                raise ValueError("Prediction order differs")
            state["holdout"][arm] = score_by_type(rows, records)
            for p in (output, output.with_suffix(".jsonl")):
                state["files"][str(p.relative_to(root))] = sha256(p.read_bytes()).hexdigest()
        if any(adapter_hashes(path) != expected[a] for a, path in paths.items()):
            raise ValueError("A source adapter changed during replay")
        report("complete")
    except Exception as error:
        state["error"] = repr(error)
        report("failed")
        raise

if __name__=="__main__":
    import sys
    mode = sys.argv[2] if len(sys.argv) > 2 else "train"
    if mode == "corrected":
        run(Path(sys.argv[1]), corrected=True)
    else:
        {"train": run, "transfer": run_transfer}[mode](Path(sys.argv[1]))
