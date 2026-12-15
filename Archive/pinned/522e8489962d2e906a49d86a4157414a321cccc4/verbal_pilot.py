"""Q15. Sample the same eligible training questions under four verbal prompts."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import random
import re

from chain_pair import BASE_REVISION, SEED, adapter_hashes
from group_recipes import TEMPLATES, allocate_run, prompt_for, template_of, training_pool
from group_workflow import drive_results, read_rows, write_json
from reward import INVALID, parse_answer
from verbal_format import format_level

PARENT = "12-04-23-31_C_sft-grpo-T48-fromT35-chain"
PROMPTS = {
    "original": prompt_for("{expression}", "split_multiplication")[0]["content"],
    "longhand": "Solve {expression}. Use ordinary arithmetic. When multiplying two two-digit numbers, show the tens product and the ones product on separate lines, add them, then finish the question. Use one line per operation. End with FINAL: and the integer answer.",
    "headings": "Problem: {expression}. For a two-digit by two-digit multiplication, write a short worksheet. Label the equations Tens product, Ones product, Sum, and Remaining operation. For other questions, use only the operations given. Write FINAL: and the integer answer on the last line.",
    "distribute": "Calculate {expression}. Work step by step. For two-digit multiplication, write the second factor in expanded form yourself. Apply the distributive property on separate equation lines, combine the products, and finish any remaining operation. End with FINAL: followed by the integer answer.",
}
LABEL = re.compile(r"^\s*(?:tens product|ones product|sum|remaining operation)\s*:\s*", re.I)


def choose_rows(rows):
    eligible = set(training_pool(rows, "split_multiplication"))
    buckets = {t: sorted((r for r in rows if r["id"] in eligible and template_of(r["expression"]) == t),
                         key=lambda r: r["id"]) for t in TEMPLATES}
    rnd = random.Random(SEED)
    counts = (5, 5, 5, 5, 4, 24)
    chosen = [r for t, k in zip(TEMPLATES, counts) for r in rnd.sample(buckets[t], k)]
    rnd.shuffle(chosen)
    return chosen


def linked(text):
    # Only remove fixed headings and allow a preceding written place-value line.
    work = [LABEL.sub("", line) for line in text.strip().splitlines() if line.strip()]
    return len(work) >= 5 and format_level("\n".join(work[-5:])) == 4


def summarize(draws, lookup):
    hard = [d for d in draws if template_of(lookup[d["id"]]["expression"]) == TEMPLATES[-1]]
    easy = [d for d in draws if template_of(lookup[d["id"]]["expression"]) != TEMPLATES[-1]]
    def right(d):
        return parse_answer(d["completion"]) == int(lookup[d["id"]]["answer"])
    return dict(hard_correct=sum(map(right,hard)),other_correct=sum(map(right,easy)),
                hard_linked=sum(linked(d["completion"]) for d in hard),
                hard_linked_correct=sum(linked(d["completion"]) and right(d) for d in hard),
                linked_correct_questions=len({d["id"] for d in hard if linked(d["completion"]) and right(d)}),
                invalid=sum(parse_answer(d["completion"]) == INVALID for d in draws))


def run(kit):
    import torch
    import baseline
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed
    from huggingface_hub import snapshot_download
    from group_model import completion_length, load_model

    if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("Q15 requires a single L4")
    root = drive_results()
    if list((root/"configs").glob("*_F_prompt-generation-Q15-fromT48-worksheet/run.json")):
        raise FileExistsError("Q15 already exists. Inspect the original run.")
    source = root/"checkpoints"/PARENT/"structure/step-0150"
    cfg = allocate_run(root/"configs","F_prompt-generation","Q15","T48",notebook_feature="worksheet")
    folder = root/"evaluations/train"/cfg.name
    folder.mkdir(parents=True)
    rows = choose_rows(read_rows(kit/"train.csv"))
    lookup = {r["id"]:r for r in rows}
    record = dict(task="Q15",from_task="T48",owner="H.W.",run_id=cfg.name,source_run=PARENT,
                  source_checkpoint="structure/step-0150",source_hashes=adapter_hashes(source),
                  gpu=torch.cuda.get_device_name(),prompts=PROMPTS,training_ids=list(lookup),
                  draws=4,temperature=1.0,max_tokens=128,seed=SEED,metrics={})
    def status(stage):
        record.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(cfg/"run.json",record)
        print(cfg.name,stage,flush=True)
    try:
        status("loading original T48")
        baseline.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,
                                          allow_patterns=["*.safetensors","*.json","merges.txt"])
        base,tok = load_model()
        model = PeftModel.from_pretrained(base,str(source)).eval()
        model.requires_grad_(False)
        ends = model.generation_config.eos_token_id
        config = GenerationConfig(max_new_tokens=128,do_sample=True,num_return_sequences=4,temperature=1.,
                                  top_p=1.,top_k=None,repetition_penalty=1.,pad_token_id=tok.pad_token_id,
                                  bos_token_id=tok.bos_token_id,eos_token_id=ends)
        eos=set(ends if isinstance(ends,list) else [ends])
        for name,prompt in PROMPTS.items():
            status("sampling "+name)
            set_seed(SEED)
            draws=[]
            with (folder/(name+".jsonl")).open("w") as output:
                for start in range(0,len(rows),8):
                    batch=rows[start:start+8]
                    prompts=[tok.apply_chat_template([{"role":"user","content":prompt.format(expression=r["expression"])}],
                              tokenize=False,add_generation_prompt=True) for r in batch]
                    inputs=tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to(model.device)
                    with torch.inference_mode():
                        tokens=model.generate(**inputs,generation_config=config,use_cache=True)[:,inputs["input_ids"].shape[1]:]
                    texts=tok.batch_decode(tokens,skip_special_tokens=True)
                    for i,(ids,text) in enumerate(zip(tokens.tolist(),texts,strict=True)):
                        length,finished=completion_length(ids,eos)
                        d=dict(id=batch[i//4]["id"],draw=i%4,completion=text,tokens=length,finished=finished)
                        draws.append(d)
                        output.write(json.dumps(d)+"\n")
            assert len(draws)==192 and set(Counter(d["id"] for d in draws).values())=={4}
            record["metrics"][name]=summarize(draws,lookup)
        reference=record["metrics"]["original"]
        record["eligible_prompts"]=[n for n,m in record["metrics"].items() if n!="original"
              and m["linked_correct_questions"]>=4 and m["other_correct"]>=reference["other_correct"]-8]
        status("complete")
    except Exception as exc:
        record["error"]=repr(exc)
        status("failed")
        raise


if __name__ == "__main__":
    cli=ArgumentParser()
    cli.add_argument("kit",type=Path)
    run(cli.parse_args().kit)
