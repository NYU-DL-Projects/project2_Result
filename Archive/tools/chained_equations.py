"""T58. Compare strict and chained equation SFT from the same T48 adapter."""
import ast
import gc
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import standard_trace as original
from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from group_recipes import TEMPLATES, allocate_run, recipe, template_of
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer

CONTROL = "12-05-17-30_C_sft-grpo-T56-fromT48-equations"
DEMO_HASH = "517659d0f42fecaa24faf720af1479167d184762307209c4fde119ec495ab851"
SPLIT_HASH = "92bbf4ee9c7d9d25244faaa66736b13ef5ae4ca75ed1d79d22101e744e4ad791"
RELAXED = ("Calculate {expression}. Use standard order of operations. Show your calculation. "
           "You may use separate equation lines or a chain of equal expressions on one line. "
           "Finish every operation in the original expression before writing FINAL: followed "
           "by the integer answer on a separate line. " + "To multiply" + original.PROMPT.split("To multiply",1)[1])
HARD = "DD * DD - DD"
OPERATORS = (ast.Add, ast.Sub, ast.Mult)
NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.UAdd, ast.USub, ast.Constant, *OPERATORS)
NORMALIZE = str.maketrans({"×":"*", "−":"-", "＝":"="})


def relaxed_trace(text):
    lines = text.strip().splitlines()
    if len(lines) < 2 or not original.FINAL.fullmatch(lines[-1].strip()):
        return False
    for line in lines[:-1]:
        parts = line.translate(NORMALIZE).split("=")
        if len(parts) < 2:
            return False
        operation = False
        for part in parts:
            part = part.strip()
            if not re.fullmatch(r"[0-9+*() \t-]+", part):
                return False
            try:
                tree = ast.parse(part, mode="eval")
            except (SyntaxError, ValueError, RecursionError):
                return False
            for node in ast.walk(tree):
                if not isinstance(node,NODES) or (isinstance(node,ast.Constant) and type(node.value) is not int):
                    return False
                operation |= isinstance(node,ast.BinOp)
        if not operation:
            return False
    return True


def has_chain(text):
    return any(line.translate(NORMALIZE).count("=")>=2 for line in text.strip().splitlines()[:-1])


def paired_demos(samples, eligible, strict):
    lookup = {}
    chains = {}
    for line in samples.splitlines():
        d = json.loads(line)
        row = eligible[d["id"]]
        if not d["finished"] or parse_answer(d["completion"]) != int(row["answer"]):
            continue
        text = d["completion"].strip()
        item = dict(id=d["id"],sample=d["sample"],text=text)
        lookup[(d["id"],d["sample"])] = item
        if has_chain(text) and relaxed_trace(text):
            chains.setdefault(row["expression"],item)
    alternate = []
    for demo in strict:
        if lookup[(demo["id"],demo["sample"])] != demo or not original.strict_trace(demo["text"]):
            raise ValueError("Strict demonstration differs from the archived model completion")
        alternate.append(chains.get(eligible[demo["id"]]["expression"],demo))
    if len({d["id"] for d in strict}) != len(strict) or [d["id"] for d in strict] != [d["id"] for d in alternate]:
        raise ValueError("Unmatched SFT expressions")
    return alternate


def conversation(expression, style):
    prompt = RELAXED if style=="relaxed" else original.PROMPT
    return [{"role":"user","content":prompt.format(expression=expression)}]


def masked_chain_example(tok, expression, text):
    if not relaxed_trace(text):
        raise ValueError("Expected a complete equation trace and a separate final line")
    prompt = tok.apply_chat_template(conversation(expression,"relaxed"),tokenize=True,add_generation_prompt=True)
    response = tok(text,add_special_tokens=False,return_offsets_mapping=True)
    working = "".join(text.splitlines(keepends=True)[:-1])
    hidden = set()
    for match in re.finditer(r"[0-9]+",working):
        start,end = match.span()
        if start and working[start-1] in "+-−":
            prefix = working[:start-1].rstrip(" \t")
            if not prefix or prefix[-1] in "=＊*+-−(\n":
                start-=1
        hidden.update(range(start,end))
    labels = [-100 if any(i in hidden for i in range(lo,hi)) else token
              for token,(lo,hi) in zip(response.input_ids,response.offset_mapping,strict=True)]
    return dict(input_ids=prompt+response.input_ids+[tok.eos_token_id],
                labels=[-100]*len(prompt)+labels+[tok.eos_token_id])


def product_only(expression, completion):
    """Compare output strings only. No expected intermediate value is computed."""
    a,b,c = re.fullmatch(r"(\d+) \* (\d+) - (\d+)",expression).groups()
    final = parse_answer(completion)
    if final == INVALID:
        return False
    work = "\n".join(completion.strip().splitlines()[:-1]).translate(NORMALIZE)
    if re.search(rf"-\s*{c}(?!\d)",work):
        return False
    for line in work.splitlines():
        parts=line.strip().split("=")
        if len(parts)>1 and re.fullmatch(rf"(?:{a}\s*\*\s*{b}|{b}\s*\*\s*{a})",parts[0].strip()):
            last=parts[-1].strip()
            if original.FINAL.fullmatch("FINAL: "+last) and int(last)==final:
                return True
    return False


def advances(strict, relaxed):
    return (relaxed["hard_correct"]>strict["hard_correct"] and
            relaxed["all"]["correct"]>=strict["all"]["correct"])


def run(kit):
    import torch
    import baseline
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from group_model import build_adapter, full_chunks, load_model, predict, save_adapter, sft_batch

    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA L4":
        raise RuntimeError("Single NVIDIA L4 required")
    root=drive_results()
    parent=root/"checkpoints"/original.PARENT/"structure/step-0150"
    hashes=adapter_hashes(parent)
    control=root/"configs"/CONTROL
    parent_info=json.loads((control/"run.json").read_bytes())
    if hashes!=parent_info["parent_hashes"] or hashes["adapter_model.safetensors"]!=original.WEIGHTS:
        raise ValueError("T48 source mismatch")
    def checked(path,expected):
        data=path.read_bytes()
        if sha256(data).hexdigest()!=expected:raise ValueError(f"Hash mismatch: {path.name}")
        return data
    samples=checked(root/"evaluations/train"/original.PARENT/"completions.jsonl",original.SAMPLES)
    ids=json.loads(checked(control/"training_ids.json",SPLIT_HASH))
    strict=json.loads(checked(control/"demonstrations.json",DEMO_HASH))
    allow=set(ids)
    eligible={r["id"]:r for r in read_rows(kit/"train.csv") if r["id"] in allow}
    if len(eligible)!=1500 or len(strict)!=421 or allow.intersection(r["id"] for r in split_rows(kit,"holdout")):
        raise ValueError("Wrong training split")
    relaxed=paired_demos(samples,eligible,strict)
    previous=list((root/"configs").glob("*_C_sft-grpo-T58-fromT48-chains*/run.json"))
    recovery=None
    if previous:
        if len(previous)!=1:
            raise FileExistsError("Inspect the existing T58 runs")
        prior=json.loads(previous[0].read_bytes());cfg=previous[0].parent
        exact_error=repr(NameError("name 'partial' is not defined"))
        if (prior.get("error")!=exact_error or prior.get("stage")!="failed" or prior.get("fit")
                or prior.get("source_hashes")!=hashes or prior.get("matched")!=len(strict)
                or any((root/"logs"/cfg.name).iterdir()) or (root/"checkpoints"/cfg.name).exists()):
            raise FileExistsError("The existing T58 run cannot be resumed from initialization")
        recovery=dict(stage="before first trainer initialization",error=exact_error,previous_update=prior["updated_at"])
    else:
        cfg=allocate_run(root/"configs","C_sft-grpo","T58","T48",notebook_feature="chains")
    rid=cfg.name
    Path("/content/t58-run-id.txt").write_text(rid)
    ckpt=root/"checkpoints"/rid
    logs=root/"logs"/rid;logs.mkdir(parents=True,exist_ok=bool(recovery))
    write_json(cfg/"paired.json",[dict(expression=eligible[a["id"]]["expression"],strict=a,relaxed=b)
                                 for a,b in zip(strict,relaxed,strict=True)])
    write_json(cfg/"training_ids.json",ids)
    state=dict(run_id=rid,source=original.PARENT,checkpoint="structure/step-0150",control=CONTROL,
               source_hashes=hashes,base_revision=BASE_REVISION,split_sha256=SPLIT_HASH,
               demos_sha256=DEMO_HASH,samples_sha256=original.SAMPLES,gpu=torch.cuda.get_device_name(),
               prompts=dict(strict=original.PROMPT,relaxed=RELAXED),metrics={},seed=SEED,
               settings=parent_info["settings"],matched=len(strict),changed=sum(x!=y for x,y in zip(strict,relaxed)),
               gate="relaxed improves hard correct and matches or improves total correct on the training holdout")
    if recovery:state["initialization_recovery"]=recovery
    def status(stage,**kwargs):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**kwargs)
        write_json(cfg/"run.json",state)
        print(rid,stage,kwargs,flush=True)
    def release():
        gc.collect();torch.cuda.empty_cache()
    class Monitor(TrainerCallback):
        def __init__(self,stage,model,tok):
            self.stage,self.model,self.tok=stage,model,tok
        def on_log(self,args,state,control,logs=None,**kwargs):
            with (root/"logs"/rid/(self.stage+".jsonl")).open("a") as f:
                f.write(json.dumps(dict(step=state.global_step,**(logs or {})))+"\n")
        def on_step_end(self,args,state,control,**kwargs):
            if self.stage=="grpo" and state.global_step in original.CHECKS:
                save_adapter(self.model,self.tok,ckpt/f"step-{state.global_step:04d}")
            if state.global_step%25==0:status(self.stage,update=state.global_step)
    def evaluate(split,label,path,style):
        dst=root/"evaluations"/split/rid/label/"predictions.csv"
        status("evaluating "+split+" "+label)
        predict(SimpleNamespace(dtype="auto",kit=kit,adapter=path,split=split,prompt=style,output=dst,max_new_tokens=128),
                render_prompt=conversation)
        m=audit_predictions(kit,split,dst)
        traces=[json.loads(line) for line in dst.with_suffix(".jsonl").read_text().splitlines()]
        counts=Counter()
        for row,trace in zip(split_rows(kit,split),traces,strict=True):
            assert row["id"]==trace["id"]
            text=trace["completion"]
            ok=parse_answer(text)==int(row["answer"])
            syntax=relaxed_trace(text)
            counts.update(relaxed=int(syntax),strict=int(original.strict_trace(text)),chained=int(syntax and has_chain(text)),
                          joint=int(syntax and ok),capped=int(not trace["finished"]))
            if template_of(row["expression"])==HARD:
                counts.update(hard_correct=int(ok),hard_rows=1,
                              product_only_wrong=int(not ok and product_only(row["expression"],text)))
        m.update(counts);assert m["hard_rows"]==50
        write_json(dst.with_name("metrics.json"),m)
        state["metrics"].setdefault(split,{})[label]=m
        status("scored "+split+" "+label,total=m["all"]["correct"],hard=m["hard_correct"],product_only=m["product_only_wrong"])
        release()
        return m
    def fit(style,examples):
        set_seed(SEED)
        base,tok=load_model();model,count=build_adapter(base,recipe("T48"),parent)
        assert count==549888
        model.config.use_cache=False
        mask=original.masked_example if style=="strict" else masked_chain_example
        data=[mask(tok,eligible[d["id"]]["expression"],d["text"]) for d in examples]
        args=TrainingArguments(**dict(common_args(),output_dir="/content/t58-"+style),num_train_epochs=2,
                               per_device_train_batch_size=8,learning_rate=1.5e-5,optim="adamw_torch",remove_unused_columns=False)
        trainer=Trainer(model=model,args=args,train_dataset=data,data_collator=partial(sft_batch,pad_id=tok.pad_token_id),
                        callbacks=[Monitor("sft-"+style,model,tok)])
        status("sft-"+style,trainable_parameters=count);start=monotonic()
        trainer.train()
        assert trainer.state.global_step==2*((len(examples)+7)//8)
        state.setdefault("fit",{})[style]=dict(steps=trainer.state.global_step,seconds=monotonic()-start)
        save_adapter(model,tok,ckpt/("sft-"+style))
    def grpo():
        set_seed(SEED)
        base,tok=load_model();model,count=build_adapter(base,recipe("T48"),ckpt/"sft-relaxed")
        assert count==549888
        model.config.use_cache=False
        data=Dataset.from_list([dict(prompt=conversation(r["expression"],"relaxed"),answer=int(r["answer"])) for r in eligible.values()])
        def reward(completions,answer,**kwargs):
            result=[]
            for c,y in zip(completions,answer,strict=True):
                text=c[0]["content"];pred=parse_answer(text)
                result.append(0.0 if pred==INVALID else (9*int(pred==int(y))+int(relaxed_trace(text)))/10)
            with (logs/"groups.jsonl").open("a") as f:
                for i in range(0,len(result),8):
                    group=result[i:i+8];assert len(group)==8
                    f.write(json.dumps(group)+"\n")
            return result
        args=GRPOConfig(**dict(common_args(),output_dir="/content/t58-grpo"),per_device_train_batch_size=16,
                        gradient_accumulation_steps=4,max_steps=150,num_generations=8,learning_rate=1e-5,
                        lr_scheduler_type="linear",optim="adamw_torch",temperature=1.0,top_p=1.0,top_k=None,
                        beta=0,max_prompt_length=256,max_completion_length=128,loss_type="bnpo",epsilon_high=0.28,
                        scale_rewards=True,mask_truncated_completions=False,num_iterations=1,use_vllm=False,
                        remove_unused_columns=False)
        trainer=full_chunks(GRPOTrainer,SEED)(model=model,args=args,processing_class=tok,reward_funcs=reward,
                    train_dataset=data,callbacks=[Monitor("grpo",model,tok)])
        status("grpo",update=0);start=monotonic();trainer.train()
        assert trainer.state.global_step==150 and len((logs/"groups.jsonl").read_text().splitlines())==1200
        state["fit"]["grpo"]=dict(steps=150,seconds=monotonic()-start)
    try:
        status("starting")
        baseline.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,local_files_only=True)
        for style,examples in (("strict",strict),("relaxed",relaxed)):
            fit(style,examples);release()
            evaluate("holdout",style,ckpt/("sft-"+style),style)
        paired=state["metrics"]["holdout"]
        state["gate_passed"]=advances(paired["strict"],paired["relaxed"])
        for train,prompt in (("strict","relaxed"),("relaxed","strict")):
            evaluate("holdout",train+"-prompt-"+prompt,ckpt/("sft-"+train),prompt)
        if state["gate_passed"]:
            m=evaluate("validation","sft-relaxed",ckpt/"sft-relaxed","relaxed")
            if m["all"]["correct"]>=297:
                status("paused for validation record review");return
            grpo();release()
            candidates={}
            for step in original.CHECKS:
                name=f"step-{step:04d}"
                candidates[name]=evaluate("holdout",name,ckpt/name,"relaxed")
            # T56 checkpoint rule with relaxed syntax substituted for strict syntax.
            ranks={n:dict(all=m["all"],trace=dict(strict=m["relaxed"],joint=m["joint"])) for n,m in candidates.items()}
            chosen=original.select_stage(ranks);state["selected"]=chosen
            evaluate("validation",chosen,ckpt/chosen,"relaxed")
        status("complete",advanced=state["gate_passed"])
    except Exception as exc:
        status("failed",error=repr(exc));raise


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
