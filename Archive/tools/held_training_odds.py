"""Read native odds at two alternative digits seen after the same training prefix."""
from collections import Counter, defaultdict
from itertools import product
from place_value import linked_styles
from reward import parse_answer
from written_digit_forks import result_digits
from greedy_tail_credit import late_digit_ordinals
from decimal_columns import middle_places


def contrasts(rows,groups):
    results=[]
    for row,g in zip(rows,groups,strict=True):
        q=row["expression"]
        if q!=g["expression"]:
            raise ValueError("Unexpected frozen group")
        gold=int(row["answer"])
        branches=defaultdict(lambda:defaultdict(Counter))
        for text in g["texts"]:
            if not linked_styles(q,text,exact_place=True,split_factor="second"):
                continue
            hit=parse_answer(text)==gold
            digits=result_digits(text)
            for ordinal in middle_places(text,late_digit_ordinals(text)):
                prefix,digit=digits[ordinal]
                branches[prefix][digit][hit]+=1
        for prefix,options in branches.items():
            successes=[digit for digit,counts in options.items() if set(counts)=={True}]
            misses=[digit for digit,counts in options.items() if set(counts)=={False}]
            for good,bad in product(sorted(successes),sorted(misses)):
                results.append(dict(expression=q,prefix=prefix,positive_digit=good,negative_digit=bad,
                                    positive_draws=options[good][True],negative_draws=options[bad][False]))
    return results


def probe_pairs(kit,history,training,manifest):
    import json
    from hashlib import sha256
    from group_workflow import read_rows,split_rows

    raw=history.read_bytes()
    if sha256(raw).hexdigest()!=manifest:
        raise ValueError("The training-draw source changed")
    originals={r["expression"]:r for r in read_rows(kit/"train.csv")}
    excluded={r["expression"] for r in training}
    excluded.update(r["expression"] for split in ("holdout","validation") for r in split_rows(kit,split))
    groups=[g for g in map(json.loads,raw.splitlines()) if g["expression"] not in excluded]
    pairs=contrasts([originals[g["expression"]] for g in groups],groups)
    if len(pairs)!=11 or len({r["expression"] for r in pairs})!=11:
        raise ValueError("Expected eleven fixed training-only probes on distinct unused expressions")
    return pairs


def measure(adapter,training,messages,*,kit,history,manifest):
    import torch
    from group_model import load_model
    from peft import PeftModel
    pairs=probe_pairs(kit,history,training,manifest)
    base,tok=load_model("bf16")
    model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False).eval()
    out=[]
    with torch.inference_mode():
        for p in pairs:
            prefix=tok.encode(p["prefix"],add_special_tokens=False)
            ids=[tok.encode(p[k],add_special_tokens=False) for k in ("positive_digit","negative_digit")]
            if any(len(x)!=1 or tok.encode(p["prefix"]+p[k],add_special_tokens=False)!=prefix+x
                   for k,x in zip(("positive_digit","negative_digit"),ids,strict=True)):
                raise ValueError("The two alternatives must extend the same native token prefix")
            prompt=tok.apply_chat_template(messages(p["expression"]),tokenize=True,add_generation_prompt=True)
            tokens=torch.tensor([prompt+prefix],device=model.device)
            logits=model(input_ids=tokens,use_cache=False).logits[0,-1].float()
            out.append(dict(p,log_odds=float(logits[ids[0][0]]-logits[ids[1][0]])))
    return out
