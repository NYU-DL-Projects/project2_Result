"""Frozen, unrestricted generations and teacher-forced first-equation choices on training data."""
from datetime import datetime, timezone
from hashlib import sha256
import gc
import json
from pathlib import Path
import re
import sys

from group_recipes import allocate_run, training_pool
from group_workflow import drive_results, read_rows, write_json
from paired_split_sft import CORRECTED_DATA, CORRECTED_PAIRS_SHA, CORRECTED_PROMPT_SHA, PARENT, SOURCE, WEIGHT, BASE_REVISION
from soft_gate_pilot import adapter_hashes

TRAINED = "12-06-23-01_C_sft-grpo-T79-fromT67-split-direct-corrected"
SPLIT_WEIGHT = "f99881c9a64e1a9aaa621ec84a013522a4a3f234658ed2eab2f49fe2b6b6bad8"
SEED = 7791
PATTERN = re.compile(r"(?<![\d.])(\d+)\s*[*×]\s*(\d+)\s*=\s*([+-]?\d+)(?!\d|\.\d)")

def first_equation(text):
    return PATTERN.search(text.replace(r"\times", "*").replace(r"\cdot", "*"))

def first_type(expression, text):
    a, b, _ = re.findall(r"\d+", expression)
    match = first_equation(text)
    if not match:
        return "no_numeric_product"
    left, right = match.group(1, 2)
    if (left,right) in ((a,b),(b,a)):
        return "direct"
    for common, original in ((a,b),(b,a)):
        if common not in (left,right):
            continue
        part = right if left == common else left
        if part in (original[0]+"0", original[-1]):
            return "split"
    return "other_product"

def line_as_choice(expression, text):
    """Keep only an observed numeric equation. Standardize typography for equally styled candidates."""
    m = first_equation(text)
    if not m:
        return None
    a, b, _ = re.findall(r"\d+",expression)
    x, y, z = m.groups()
    if x != a:
        return None
    kind = "direct" if y==b else "split" if y==b[0]+"0" else None
    return (kind, f"{x} * {y} = {z}") if kind else None

def candidates(questions, pairs, directory):
    result = {q:{} for q in questions}
    for p in pairs:
        q = p["expression"]
        for arm in ("direct","split"):
            hit = line_as_choice(q,p[arm]["completion"])
            if not hit or hit[0]!=arm:
                raise ValueError("Unexpected first multiplication equation in a training pair")
            result[q][arm] = dict(line=hit[1],source="sft-pair")
    for source, wanted in (("free-digit","direct"),("trailing-zero","split"),("unrestricted",None)):
        for line in (directory/(source+".jsonl")).read_bytes().splitlines():
            r = json.loads(line)
            q = r["expression"]
            # The choice ends at the result; only a complete numeric line is eligible.
            first = r["completion"].split("\n",1)[0]
            if not re.fullmatch(r"\d+ *\* *\d+ *= *[+-]?\d+",first.strip()):
                continue
            hit=line_as_choice(q,first)
            if hit and (wanted is None or wanted==hit[0]) and hit[0] not in result[q]:
                result[q][hit[0]]=dict(line=hit[1],source=source,draw=r["draw"])
    return result

def write_record(f,row):
    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")

def score_choices(model, tok, render, q, alternatives):
    import torch
    prefix = tok.apply_chat_template(render(q),tokenize=True,add_generation_prompt=True)
    keys=("direct","split")
    ids=[tok.encode(alternatives[k]["line"],add_special_tokens=False) for k in keys]
    first = next(i for i,(x,y) in enumerate(zip(*ids)) if x!=y)
    a,b,_=re.findall(r"\d+",q)
    if [tok.decode(tokens[first:first+1]) for tokens in ids] != [b[-1],"0"]:
        raise ValueError("First divergence is not the matched operand digit")
    width=max(map(len,ids))
    seq=torch.tensor([prefix+x+[tok.pad_token_id]*(width-len(x)) for x in ids],device=model.device)
    mask=torch.tensor([[1]*(len(prefix)+len(x))+[0]*(width-len(x)) for x in ids],device=model.device)
    with torch.inference_mode():
        logits=model(input_ids=seq,attention_mask=mask,use_cache=False).logits[:,len(prefix)-1:-1].float()
        logprobs=logits.log_softmax(-1)
        # Both candidates have identical history at their first differing token. Use one logit vector.
        fork=logprobs[0,first]
        values={}
        for j,(k,x) in enumerate(zip(keys,ids)):
            token_scores=logprobs[j,torch.arange(len(x),device=model.device),x]
            values[k]=dict(first_logp=fork[x[first]].item(),line_logp=token_scores.sum().item(),
                           mean_line_logp=token_scores.mean().item(),tokens=len(x))
    return dict(expression=q,common_prefix=tok.decode(ids[0][:first]),**values)

def run(kit):
    import torch, group_model
    from huggingface_hub import snapshot_download
    from transformers import GenerationConfig, set_seed
    from peft import PeftModel
    from group_model import completion_length
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA L4":
        raise RuntimeError("Requires one NVIDIA L4")
    root=drive_results();cfg=root/"configs";trained=json.loads((cfg/TRAINED/"run.json").read_bytes())
    sampling=json.loads((cfg/CORRECTED_DATA/"run.json").read_bytes())
    archived=root/"evaluations/train"/CORRECTED_DATA
    raw=(archived/"pairs.json").read_bytes()
    if trained["stage"]!="complete" or trained["data_run"]!=CORRECTED_DATA or sha256(raw).hexdigest()!=CORRECTED_PAIRS_SHA:
        raise ValueError("Unexpected training lineage")
    text=sampling["prompt"]
    if trained["prompt"]!=[{"role":"user","content":text}] or sha256(text.encode()).hexdigest()!=CORRECTED_PROMPT_SHA:
        raise ValueError("Corrected collection/training prompt differs")
    def render(q):
        return [{"role":"user","content":text.replace("{expression}",q)}]
    pairs=json.loads(raw)
    seen={p["expression"] for p in pairs}
    idset=set(json.loads((cfg/CORRECTED_DATA/"questions.json").read_bytes())["train"])
    train=read_rows(kit/"train.csv")
    if not idset<=set(training_pool(train,"standard")):
        raise ValueError("Expected only training IDs")
    qs=sorted(r["expression"] for r in train if r["id"] in idset)
    if len(seen)!=16 or len(set(qs))!=len(qs) or len(qs)!=248 or not seen<=set(qs):
        raise ValueError("Training panels differ")
    weights={"parent":root/"checkpoints"/PARENT/SOURCE,"split":root/"checkpoints"/TRAINED/"split/adapter"}
    expected={"parent":trained["source_hashes"],"split":trained["fit"]["split"]["hashes"]}
    if expected["parent"]["adapter_model.safetensors"]!=WEIGHT or expected["split"]["adapter_model.safetensors"]!=SPLIT_WEIGHT:
        raise ValueError("Expected frozen T67/T79 weights")
    for k,path in weights.items():
        if adapter_hashes(path)!=expected[k]:raise ValueError("Adapter hash mismatch")
    if any(cfg.glob("*_C_sft-grpo-T79-fromT67-split-direct-choices/run.json")):
        raise FileExistsError("Inspect the existing first-line diagnostic")
    dst=allocate_run(cfg,"C_sft-grpo","T79","T67",description="choices",notebook_feature="split-direct")
    out=root/"evaluations/train"/dst.name;out.mkdir(parents=True,exist_ok=False)
    alts=candidates(qs,pairs,archived)
    write_json(dst/"questions.json",{"seen":sorted(seen),"unused":sorted(set(qs)-seen)})
    write_json(dst/"alternatives.json",alts)
    state=dict(run_id=dst.name,trained=TRAINED,parent=PARENT,source=SOURCE,weights=expected,gpu=torch.cuda.get_device_name(),
               prompt=text,base_revision=BASE_REVISION,seed=SEED,temperature=1.0,top_p=1.0,top_k=0,
               max_new_tokens=128,draws=8,decoding="unrestricted",files={})
    def report(stage,**kw):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**kw)
        write_json(dst/"run.json",state);print(dst.name,stage,kw,flush=True)
    def seal(path):
        state["files"][path.name]=sha256(path.read_bytes()).hexdigest()
    try:
        report("loading")
        group_model.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,
                allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        for k,path in weights.items():
            base,tok=group_model.load_model("bf16")
            model=PeftModel.from_pretrained(base,str(path),is_trainable=False).eval()
            model.requires_grad_(False)
            eos=model.generation_config.eos_token_id
            ends=set(eos if isinstance(eos,list) else [eos])
            report("likelihood",checkpoint=k,completed=0)
            output=out/(k+"-choices.jsonl")
            with output.open("x") as f:
                for q in qs:
                    if len(alts[q])==2:write_record(f,score_choices(model,tok,render,q,alts[q]))
            seal(output)
            for mode,draws in (("greedy",1),("samples",8)):
                options=dict(max_new_tokens=128,do_sample=draws>1,num_return_sequences=draws,num_beams=1,
                             eos_token_id=eos,pad_token_id=tok.pad_token_id,repetition_penalty=1.0)
                if draws>1:options.update(temperature=1.0,top_p=1.0,top_k=0)
                config=GenerationConfig(**options);set_seed(SEED)
                output=out/(k+"-"+mode+".jsonl")
                report(mode,checkpoint=k,completed=0)
                with output.open("x") as f:
                    for start in range(0,len(qs),8):
                        batch=qs[start:start+8]
                        strings=[tok.apply_chat_template(render(q),tokenize=False,add_generation_prompt=True) for q in batch]
                        x=tok(strings,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
                        with torch.inference_mode():
                            generated=model.generate(**x,generation_config=config,use_cache=True)[:,x.input_ids.shape[1]:]
                        texts=tok.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                        for i,(answer,tokens) in enumerate(zip(texts,generated.tolist(),strict=True)):
                            size,finished=completion_length(tokens,ends)
                            write_record(f,dict(expression=batch[i//draws],draw=i%draws,completion=answer,tokens=size,finished=finished))
                        if (start+len(batch))%64==0:
                            f.flush(); report(mode,checkpoint=k,completed=start+len(batch))
                seal(output)
            del model,base
            gc.collect();torch.cuda.empty_cache()
        if any(adapter_hashes(p)!=expected[k] for k,p in weights.items()):raise ValueError("Frozen weights changed")
        report("complete",completed=len(qs))
    except Exception as error:
        report("failed",error=repr(error));raise

if __name__=="__main__":
    run(Path(sys.argv[1]))
