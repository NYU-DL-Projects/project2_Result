"""Frozen T56, Q19. Only expression text reaches the generator."""
import csv
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from reward import parse_answer

PARENT = "12-05-17-30_C_sft-grpo-T56-fromT48-equations"
ALLOW_SHA = "92bbf4ee9c7d9d25244faaa66736b13ef5ae4ca75ed1d79d22101e744e4ad791"
BASE = "7ae557604adf67be50417f59c2c2f167def9a775"
DRAW_COUNT = 8
MIN_EXPRESSIONS = 50
SEED = 42
PROMPT = ("Calculate {expression}. Use standard order of operations. Write one or more calculation lines. "
          "Write each operation as number operator number = number. Use one equation per line. "
          "On a separate last line write FINAL: followed by the integer answer. ")
PROMPTS = {
    "original": PROMPT + "To multiply two two-digit numbers, split the second number into tens and ones, multiply by each part, then add the partial products.",
    "digit_steps": PROMPT + ("To multiply two two-digit numbers, first multiply the first number by the ones digit of the second. "
                             "Then multiply the first number by the tens digit of the second. Multiply that result by ten. "
                             "Add the two partial products and finish the subtraction."),
}
HARD = re.compile(r"([0-9]{2}) \* ([0-9]{2}) - ([0-9]{2})")
PRODUCT = re.compile(r"(?<![.0-9])([0-9]+)\s*\*\s*([0-9]+)(?![.0-9])")
TRANSLATE = str.maketrans({"×":"*", "·":"*", "−":"-", "＝":"=", "＊":"*"})


def products_in_work(expression, completion):
    """Read written factor pairs only. Never grade a right-hand value."""
    left, right, _ = HARD.fullmatch(expression).groups()
    text = re.split(r"(?im)^\s*FINAL\s*:", completion, maxsplit=1)[0]
    text = text.translate(TRANSLATE).replace(r"\times", "*").replace(r"\cdot", "*")
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", text)
    def pair(x, y):
        return tuple(sorted((x.lstrip("0") or "0", y.lstrip("0") or "0")))
    # Lookahead also recognizes adjacent products in an unparenthesized chain.
    written = Counter(pair(*m.groups()) for m in re.finditer("(?="+PRODUCT.pattern+")", text))
    for whole, split in ((left,right), (right,left)):
        for tens in (split[0]+"0", split[0]):
            required = Counter((pair(whole,split[1]), pair(whole,tens)))
            if all(written[p] >= n for p,n in required.items()):
                return True
    return False


def training_questions(rows, allowed):
    eligible = [r for r in rows if r["id"] in allowed and HARD.fullmatch(r["expression"])]
    questions = {r["expression"]: int(r["answer"]) for r in eligible}
    if len(eligible) != 250 or len(questions) != 250:
        raise ValueError("Expected 250 distinct eligible training expressions")
    # Detach course IDs before setting order, batching, sampling or scoring.
    expressions = sorted(questions)
    random.Random(SEED).shuffle(expressions)
    return questions, expressions


def score(draws, labels, draw_count=DRAW_COUNT):
    flags = Counter()
    correct, both, joint = set(), set(), set()
    counts = Counter()
    seen = set()
    for d in draws:
        expr, text = d["expression"], d["completion"]
        if (expr, d["draw"]) in seen or not 0 <= d["draw"] < draw_count:
            raise ValueError("Duplicate or invalid draw")
        seen.add((expr,d["draw"]))
        counts[expr] += 1
        right = parse_answer(text) == labels[expr]
        method = products_in_work(expr, text)
        if right: correct.add(expr)
        if method: both.add(expr)
        if method and right: joint.add(expr)
        flags.update(correct=int(right), both=int(method), joint=int(right and method),
                     capped=int(not d["finished"]))
    if counts != Counter({e:draw_count for e in labels}):
        raise ValueError("Incomplete sampling")
    return dict(draws=len(seen), expressions=len(counts), draws_by_outcome=dict(flags),
                correct_expressions=len(correct), both_expressions=len(both),
                qualifying_expressions=sorted(joint))


def coverage_at_sizes(draws, labels, sizes):
    return {str(size): score((row for row in draws if row["draw"] < size), labels, size)
            for size in sizes}


REVISION = ("Solve the original expression again using a different route. Show the multiplication by the ones "
            "and the multiplication by the tens on separate lines before combining them. Work out the numbers "
            "yourself. Finish with FINAL: and the integer on its own line.")


def checked_draws(path, expressions, count):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = [(e,i) for block in range(0,count,DRAW_COUNT) for e in expressions
                for i in range(block,block+DRAW_COUNT)]
    if [(r["expression"],r["draw"]) for r in rows] != expected:
        raise ValueError(f"Incomplete or reordered draws in {path.name}")
    if any(set(r) != {"expression","draw","completion","tokens","finished"} or
           not isinstance(r["completion"],str) or not 0 < r["tokens"] <= 128 or
           type(r["finished"]) is not bool for r in rows):
        raise ValueError(f"Invalid draw records in {path.name}")
    return rows


def run(kit, hot_groups=False, resume_hot=None, revise_from=None):
    import torch
    import baseline
    from peft import PeftModel
    from transformers import GenerationConfig, set_seed
    from huggingface_hub import snapshot_download
    from group_model import completion_length, load_model
    from group_recipes import allocate_run
    from group_workflow import drive_results, write_json
    from chain_pair import adapter_hashes

    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Use the original T56 Colab L4")
    root = drive_results()
    cfg = root/"configs"/PARENT
    original = json.loads((cfg/"run.json").read_text())
    if original["stage"]!="complete" or original["selected"]!="step-0100" or original["prompt"]!=PROMPTS["original"]:
        raise ValueError("Wrong T56 parent or checkpoint")
    allow_bytes = (cfg/"training_ids.json").read_bytes()
    if sha256(allow_bytes).hexdigest()!=ALLOW_SHA:
        raise ValueError("Unexpected T56 training split")
    allowed = set(json.loads(allow_bytes))
    if len(allowed)!=1500:
        raise ValueError("Unexpected training pool")
    with (kit/"train.csv").open(newline="") as f:
        labels, expressions = training_questions(csv.DictReader(f), allowed)
    source = root/"checkpoints"/PARENT/"step-0100"
    hashes = adapter_hashes(source)
    expected = {"adapter_model.safetensors": "7bed763c9bb06d2cdbbf7daa5986933be02c5c331636ab20e2757980fcbe227f",
                "adapter_config.json": "0da756273f6767829fd3b776a8071722eb6e0c11c758862269539c8e65bf0b25"}
    if any(hashes.get(key) != value for key, value in expected.items()):
        raise ValueError("Unexpected frozen T56 step 100 adapter")
    if resume_hot and not hot_groups or revise_from and hot_groups:
        raise ValueError("Choose either temperature sampling or blind revision")
    suffix = "-blind-revise" if revise_from else "-g32-hot" if hot_groups else ""
    if resume_hot:
        folder = root/"configs"/resume_hot
        if folder.parent != root/"configs" or not folder.name.endswith("_F_prompt-generation-Q19-fromT56-products-g32-hot"):
            raise ValueError("Unexpected resume path")
    else:
        if list((root/"configs").glob("*_F_prompt-generation-Q19-fromT56-products"+suffix+"/run.json")):
            raise FileExistsError("Q19 already exists. Inspect before retrying.")
        folder = allocate_run(root/"configs","F_prompt-generation","Q19","T56",description=suffix.lstrip("-"),notebook_feature="products")
    rid = folder.name
    Path("/content/q19-run-id.txt").write_text(rid)
    dst = root/"evaluations/train"/rid
    dst.mkdir(parents=True,exist_ok=bool(resume_hot))
    rec = dict(run_id=rid, source=PARENT, checkpoint="step-0100", source_hashes=hashes,
               base_revision=BASE, gpu=torch.cuda.get_device_name(), split_sha256=ALLOW_SHA,
               expressions=expressions, prompts=PROMPTS, draws_per_expression=DRAW_COUNT,
               threshold=MIN_EXPRESSIONS, seed=SEED, temperature=1.0, max_tokens=128, metrics={})
    if hot_groups:
        rec.update(temperatures={"temp1":1.0, "temp1p4":1.4}, temperature=None, sizes=[8,16,32],
                   draws_per_expression=32, prompts={"original":PROMPTS["original"]},
                   procedure="Four blocks of eight draws with independent seeds 42,43,44,45, paired across temperatures.",
                   top_p=1.0, top_k=None, max_tokens=128, split="eligible train only")
    if resume_hot:
        prior = json.loads((folder/"run.json").read_text())
        if any(prior.get(k) != v for k,v in rec.items() if k != "metrics"):
            raise ValueError("Recovery settings differ from original")
        expected_error = """TypeError("object of type 'generator' has no len()")"""
        if (prior.get("stage"),prior.get("error")) != ("failed",expected_error):
            raise ValueError("Resume is limited to the interrupted coverage calculation")
        rec["recovery"] = dict(previous_error=prior["error"], reused="temp1.jsonl",
                               sha256=sha256((dst/"temp1.jsonl").read_bytes()).hexdigest())
        reused = checked_draws(dst/"temp1.jsonl",expressions,32)
    if revise_from:
        controls = root/"configs"/revise_from
        if controls.parent != root/"configs" or not controls.name.endswith("_F_prompt-generation-Q19-fromT56-products-g32-hot"):
            raise ValueError("Expected original temperature comparison")
        hot = json.loads((controls/"run.json").read_text())
        if any(hot[k]!=rec[k] for k in ("source","checkpoint","source_hashes","split_sha256","base_revision","expressions","gpu")):
            raise ValueError("Revision inputs do not match frozen source")
        if hot["stage"]!="complete" or hot["prompts"]!={"original":PROMPTS["original"]} or hot["temperatures"]["temp1"]!=1.0:
            raise ValueError("Expected completed T56 temperature-1 control")
        path=root/"evaluations/train"/revise_from/"temp1.jsonl"
        control_draws=checked_draws(path,expressions,32)
        drafts=[d for d in control_draws if d["draw"]<8]
        rec.update(control_run=revise_from,control_sha256=sha256(path.read_bytes()).hexdigest(),
                   prompts={"original":PROMPTS["original"],"revision":REVISION},temperature=1.0,
                   top_k=None,top_p=1.0,seed=43,draws_per_expression=8,
                   procedure="Blind revision of each original draw 0-7. Compare against independent draws 8-15. Both routes use eight drafts and eight additional answers.")
    def status(stage):
        rec.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(folder/"run.json",rec)
        print(rid,stage,flush=True)
    try:
        status("loading frozen checkpoint")
        baseline.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE,local_files_only=True)
        base,tok=load_model()
        model=PeftModel.from_pretrained(base,str(source),is_trainable=False).eval()
        model.requires_grad_(False)
        assert not any(p.requires_grad for p in model.parameters())
        ends=model.generation_config.eos_token_id
        eos=set(ends if isinstance(ends,list) else [ends])
        options=GenerationConfig(max_new_tokens=128,do_sample=True,num_return_sequences=DRAW_COUNT,
                                 temperature=1.0,top_p=1.0,top_k=None,repetition_penalty=1.0,
                                 bos_token_id=tok.bos_token_id,eos_token_id=ends,pad_token_id=tok.pad_token_id)
        if revise_from:
            options.num_return_sequences = 1
            set_seed(43)
            rewrites=[]
            with (dst/"revisions.jsonl").open("x") as f:
                for start in range(0,len(drafts),32):
                    if start%256 == 0:
                        status(f"blind revisions {start}/{len(drafts)}")
                    block=drafts[start:start+32]
                    chats=[[{"role":"user","content":PROMPTS["original"].format(expression=d["expression"])},
                            {"role":"assistant","content":d["completion"]},{"role":"user","content":REVISION}] for d in block]
                    texts=[tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True) for chat in chats]
                    inputs=tok(texts,padding=True,return_tensors="pt",add_special_tokens=False).to(model.device)
                    with torch.inference_mode():
                        gen=model.generate(**inputs,generation_config=options,use_cache=True)[:,inputs["input_ids"].shape[1]:]
                    for draft, ids, text in zip(block,gen.tolist(),tok.batch_decode(gen,skip_special_tokens=True),strict=True):
                        length,finished=completion_length(ids,eos)
                        row=dict(expression=draft["expression"],draw=draft["draw"],completion=text,tokens=length,finished=finished)
                        f.write(json.dumps(row)+"\n")
                        rewrites.append(row)
                    f.flush()
            rec["metrics"]["revisions"]=score(rewrites,labels)
            rewritten_pool=drafts+[dict(d,draw=d["draw"]+8) for d in rewrites]
            rec["metrics"]["drafts_plus_revisions"]=score(rewritten_pool,labels,16)
            rec["metrics"]["independent16"]=score([d for d in control_draws if d["draw"]<16],labels,16)
            rec["qualifying_expressions"]=rec["metrics"]["drafts_plus_revisions"]["qualifying_expressions"]
            rec["gate_passed"]=len(rec["qualifying_expressions"])>=MIN_EXPRESSIONS
            assert adapter_hashes(source)==hashes
            status("complete")
            return
        if hot_groups:
            arms = [(key, PROMPTS["original"], temperature) for key, temperature in rec["temperatures"].items()]
        else:
            arms = [(name, prompt, 1.0) for name, prompt in PROMPTS.items()]
        count = rec["draws_per_expression"]
        support = set()
        for arm, prompt, temperature in arms:
            options.temperature = temperature
            if resume_hot and arm == "temp1":
                rec["metrics"][arm] = coverage_at_sizes(reused,labels,rec["sizes"])
                support.update(rec["metrics"][arm][str(count)]["qualifying_expressions"])
                status("verified and scored existing temp1")
                continue
            draws = []
            with (dst/(arm+".jsonl")).open("x") as f:
                for offset in range(0, count, DRAW_COUNT):
                    set_seed(SEED + offset // DRAW_COUNT)
                    for start in range(0,len(expressions),8):
                        if start % 48 == 0:
                            status(f"sampling {arm} draws {offset+1}–{offset+DRAW_COUNT} {start}/250")
                        batch=expressions[start:start+8]
                        chats=[[{"role":"user","content":prompt.format(expression=e)}] for e in batch]
                        texts=[tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True) for chat in chats]
                        inputs=tok(texts,padding=True,return_tensors="pt",add_special_tokens=False).to(model.device)
                        with torch.inference_mode():
                            gen=model.generate(**inputs,generation_config=options,use_cache=True)[:,inputs["input_ids"].shape[1]:]
                        for i,(token_ids,text) in enumerate(zip(gen.tolist(),tok.batch_decode(gen,skip_special_tokens=True),strict=True)):
                            length,finished=completion_length(token_ids,eos)
                            row=dict(expression=batch[i//DRAW_COUNT],draw=offset+i%DRAW_COUNT,completion=text,tokens=length,finished=finished)
                            f.write(json.dumps(row)+"\n")
                            draws.append(row)
                        f.flush()
            if hot_groups:
                by_size = coverage_at_sizes(draws, labels, rec["sizes"])
                rec["metrics"][arm] = by_size
                support.update(by_size[str(count)]["qualifying_expressions"])
            else:
                rec["metrics"][arm] = score(draws, labels)
                support.update(rec["metrics"][arm]["qualifying_expressions"])
            status("scored "+arm)
        rec.update(qualifying_expressions=sorted(support),gate_passed=len(support)>=MIN_EXPRESSIONS)
        assert adapter_hashes(source)==hashes
        status("complete")
    except Exception as exc:
        rec["error"]=repr(exc)
        status("failed")
        raise


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("kit", type=Path)
    parser.add_argument("--hot-groups", action="store_true")
    parser.add_argument("--resume-hot")
    parser.add_argument("--revise-from")
    args = parser.parse_args()
    run(args.kit, args.hot_groups,args.resume_hot,args.revise_from)
