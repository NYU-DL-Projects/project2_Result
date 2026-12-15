"""Q23. Compare the saved Q21 collection against fixed-syntax training draws from frozen T67."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from equation_layout import EquationLayout, LAYOUT, SEPARATORS
from group_recipes import allocate_run
from group_workflow import drive_results, read_rows, split_rows, write_json
from linked_surface import working_equations
from place_value import linked_styles
from reward import INVALID, parse_answer
from soft_gate_pilot import BASE_REVISION, adapter_hashes
from split_trial import ARM, PARENT, SOURCE, T66, WEIGHT, eligible_questions
from staged_rollouts import SEED, DRAW_COUNT, conversation

Q21 = "12-06-17-26_D_grpo-reward-sampling-Q21-fromT67-staged-split"
Q22 = "12-06-17-52_D_grpo-reward-sampling-Q22-fromT67-trailing-zero"
T76 = "12-06-15-49_D_grpo-reward-sampling-T76-fromT67-split-bonus"
THRESHOLD = 30
FEATURE = "equation-layout"

def read_records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]

def is_direct(expression, text):
    a,b = expression.split(" - ")[0].split(" * ")
    def contains(term):
        if isinstance(term, str):
            return False
        op, left, right = term
        return (op == "Mult" and (left,right) in ((a,b),(b,a))) or contains(left) or contains(right)
    return any(contains(term) for sides in working_equations(text.strip().splitlines()[:-1]) for term in sides)

def summarize(records, labels, constrained):
    stages = ("finished","layout","both","added","subtracted","linked","joint","correct","invalid","capped")
    counts = Counter(dict.fromkeys(stages,0))
    distinct = {key:set() for key in stages}
    eligible = {}
    expected = [(q,d) for q in labels for d in range(DRAW_COUNT)]
    if [(r["expression"],r["draw"]) for r in records] != expected:
        raise ValueError("Draw/question order differs from Q21")
    for row in records:
        q, text = row["expression"],row["completion"]
        size,finished = row["tokens"],row["finished"]
        if not 1<=size<=128 or (not finished and size!=128):
            raise ValueError("Unexpected generation length")
        final = parse_answer(text)
        progress = set()
        linked = bool(linked_styles(q,text,progress=progress))
        full = LAYOUT.fullmatch(text) is not None
        if constrained and finished and not full:
            raise ValueError("Finished completion violates the fixed syntax")
        events = dict(finished=finished,layout=full,both="both" in progress,added="added" in progress,
                      subtracted="subtracted" in progress,linked=linked,joint=linked and final==labels[q],
                      correct=final==labels[q],invalid=final==INVALID,capped=not finished)
        for name,hit in events.items():
            if hit:
                counts[name]+=1
                distinct[name].add(q)
        if events["joint"] and finished:
            eligible.setdefault(q,row)
    return dict(draws=len(records),counts=dict(counts),distinct={k:len(v) for k,v in distinct.items()},
                joint_expressions=sorted(distinct["joint"])),eligible

def matched_controls(root, labels, eligible):
    direct={}
    sources=[(Q21,"onepass"),(Q22,"trailing-zero")]+[(T76,k) for k in ("first","second","either","wide-ordinary","wide-hot")]
    for source,arm in sources:
        if len(direct)==len(eligible):
            break
        for row in read_records(root/"evaluations/train"/source/(arm+".jsonl")):
            q,text=row["expression"],row["completion"]
            if (q in eligible and q not in direct and row["finished"] and parse_answer(text)==labels[q]
                    and is_direct(q,text) and not linked_styles(q,text)):
                direct[q]=dict(source=source,arm=arm,draw=row["draw"],completion=text)
    return [dict(expression=q,split=eligible[q],direct=direct[q]) for q in sorted(direct)]

def run(kit):
    import baseline, torch
    from group_model import load_model, completion_length
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import GenerationConfig, LogitsProcessorList, set_seed

    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA L4":
        raise RuntimeError("Select the project L4")
    root=drive_results()
    config=root/"configs"
    source=root/"checkpoints"/PARENT/SOURCE
    hashes=adapter_hashes(source)
    prev=json.loads((config/Q21/"run.json").read_bytes())
    if prev["stage"]!="complete" or prev["source_hashes"]!=hashes or hashes["adapter_model.safetensors"]!=WEIGHT:
        raise ValueError("Unexpected source or Q21 reference")
    ex=json.loads((config/T66/"questions.json").read_bytes())["excluded"]
    rows=eligible_questions(read_rows(kit/"train.csv"),ex)
    questions=[r["expression"] for r in rows]
    labels={r["expression"]:int(r["answer"]) for r in rows}
    ids=[r["id"] for r in rows]
    if len(labels)!=248 or ids!=json.loads((config/Q21/"questions.json").read_bytes())["train"]:
        raise ValueError("Training questions differ")
    if set(labels)&{r["expression"] for split in ("holdout","validation") for r in split_rows(kit,split)}:
        raise ValueError("Training overlap")
    oldfile=root/"evaluations/train"/Q21/"onepass.jsonl"
    ordinary,_=summarize(read_records(oldfile),labels,False)
    if any(config.glob("*_D_grpo-reward-sampling-Q23-fromT67-equation-layout*/run.json")):
        raise FileExistsError("Inspect the existing Q23 run")
    dst=allocate_run(config,"D_grpo-reward-sampling","Q23","T67",notebook_feature=FEATURE)
    rid=dst.name
    out=root/"evaluations/train"/rid
    out.mkdir(parents=True,exist_ok=False)
    write_json(dst/"questions.json",dict(train=ids,excluded=sorted(ex)))
    state=dict(run_id=rid,parent=PARENT,source=SOURCE,source_hashes=hashes,reference=Q21,
               reference_sha256=sha256(oldfile.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
               base_revision=BASE_REVISION,seed=SEED,temperature=1.0,top_p=1.0,top_k=None,draws=DRAW_COUNT,
               max_new_tokens=128,prompt=conversation("{expression}",[],"onepass")[0]["content"],
               separators=SEPARATORS,threshold=THRESHOLD,ordinary=ordinary)
    def report(stage,**data):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**data)
        write_json(dst/"run.json",state)
        print(rid,stage,data.get("completed_expressions",""),flush=True)
    try:
        report("loading frozen adapter")
        baseline.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,
                                         allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        base,tok=load_model()
        tok.padding_side="left"
        model=PeftModel.from_pretrained(base,str(source),is_trainable=False).eval()
        model.requires_grad_(False)
        ends=model.generation_config.eos_token_id
        eos=set(ends if isinstance(ends,list) else [ends])
        grammar=EquationLayout(tok,eos,tok.pad_token_id)
        config_gen=GenerationConfig(max_new_tokens=128,do_sample=True,num_return_sequences=DRAW_COUNT,
                                    temperature=1.0,top_p=1.0,top_k=None,repetition_penalty=1.0,
                                    eos_token_id=ends,pad_token_id=tok.pad_token_id)
        records=[]
        set_seed(SEED)
        with (out/"layout.jsonl").open("x") as stream:
            for start in range(0,len(questions),8):
                batch=questions[start:start+8]
                prompts=[tok.apply_chat_template(conversation(q,[],"onepass"),tokenize=False,add_generation_prompt=True) for q in batch]
                inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
                width=inputs["input_ids"].shape[1]
                processor=LogitsProcessorList([grammar.processor(width)])
                with torch.inference_mode():
                    ids_out=model.generate(**inputs,generation_config=config_gen,logits_processor=processor,use_cache=True)[:,width:]
                texts=tok.batch_decode(ids_out,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                for i,(text,tokens) in enumerate(zip(texts,ids_out.tolist(),strict=True)):
                    size,finished=completion_length(tokens,eos)
                    row=dict(expression=batch[i//DRAW_COUNT],draw=i%DRAW_COUNT,completion=text,tokens=size,finished=finished)
                    records.append(row)
                    stream.write(json.dumps(row)+"\n")
                stream.flush()
                if start%32==0:report("sampling",completed_expressions=start+len(batch))
        stats,eligible=summarize(records,labels,True)
        pairs=matched_controls(root,labels,eligible)
        write_json(out/"pairs.json",pairs)
        if adapter_hashes(source)!=hashes:raise RuntimeError("Frozen adapter changed")
        report("complete",completed_expressions=len(questions),layout=stats,finished_joint=len(eligible),
               matched=len(pairs),gate_passed=len(pairs)>=THRESHOLD)
    except Exception as exc:
        report("failed",error=repr(exc))
        raise

if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
