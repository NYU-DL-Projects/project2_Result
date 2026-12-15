"""T78 token-level SFT on model-written working prefixes and supplied final labels."""
from collections import defaultdict
import re

from matched_warmup import newline_candidates

WEIGHTS = {
    "final": (0.0, 0.0, 0.0),
    "structure": (0.20, 0.0, 0.0),
    "reuse-repeat": (0.20, 0.05, 0.05),
}
NEWLINE_WEIGHT = 0.10
PLAN = ("mul", "mul", "add", "sub")
KIND = {"*":"mul", "×":"mul", "+":"add", "-":"sub", "−":"sub"}
INT = r"[0-9]+"
EQUATION = re.compile(rf"[ \t]*({INT})[ \t]*([*×+−-])[ \t]*({INT})[ \t]*=[ \t]*([+-]?{INT})[ \t]*")
FIRST = re.compile(rf"[ \t]*({INT})")
PAIR = re.compile(rf"[ \t]*({INT})[ \t]*([*×+−-])[ \t]*({INT})")
MARKER = re.compile(r"(?im)^[ \t]*FINAL[ \t]*:")


def working_prefix(draft):
    """Discard the sampled final and retain the model's own work as context."""
    marker = MARKER.search(draft)
    return (draft[:marker.start()] if marker else draft).rstrip()


def decision_sites(work, expression):
    """Character offsets in model text. The integer values never become targets."""
    shape = re.fullmatch(r"([0-9]+) \* ([0-9]+) - ([0-9]+)", expression)
    if not shape:
        raise ValueError("Expected a multiply–subtract expression")
    factors = set(shape.groups()[:2])
    products = defaultdict(list)
    sums = set()
    structure, reuse, repeat = set(), set(), set()
    seen = set()
    cursor = stage = 0
    for raw in work.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        first, pair, eq = FIRST.match(line), PAIR.match(line), EQUATION.fullmatch(line)
        key = None
        if eq:
            left, op, right, _ = eq.groups()
            kind = KIND[op]
            if kind in {"mul", "add"}:
                left, right = sorted((left, right))
            # The decision to commit to this operation is observable before
            # its equals sign. Editing the RHS does not create a new operation.
            key = (left, kind, right)
        duplicate = key is not None and key in seen
        if eq and not duplicate:
            left, op, right, value = eq.groups()
            kind = KIND[op]
            reused = False
            if kind == "mul":
                for common, part in {(left,right),(right,left)}:
                    if common in factors and (common,part) not in ((shape[1],shape[2]),(shape[2],shape[1])):
                        reused |= any(other != part for other,_ in products[common])
                        products[common].append((part,value))
            elif kind == "add":
                for branches in products.values():
                    reused |= any(a != b and (u,v) in ((left,right),(right,left))
                                  for a,u in branches for b,v in branches)
                if reused:
                    sums.add(value)
            elif kind == "sub":
                reused = left in sums and right == shape[3]
            if reused:
                # Reward completing a NEW equation that uses the model's own
                # symbols. Only the equals sign is a target, never an operand.
                reuse.add((cursor + eq.end(3), "equals"))
        if duplicate:
            repeat.add((cursor + eq.end(3), "equals"))
        if stage < len(PLAN) and line.strip():
            structure.add((cursor, "integer_start"))
            if first:
                structure.add((cursor + first.end(1), PLAN[stage]))
            if pair and KIND[pair[2]] == PLAN[stage] and not duplicate:
                structure.add((cursor + pair.end(3), "equals"))
            if eq and not duplicate and KIND[eq[2]] == PLAN[stage]:
                stage += 1
        if key is not None:
            seen.add(key)
        cursor += len(raw)
    return sorted(structure), sorted(reuse), sorted(repeat)


def make_example(tok, prompt_ids, draft, gold, expression):
    work = working_prefix(draft)
    if work:
        work += "\n"
    final = "FINAL: " + str(gold)
    w = tok(work, add_special_tokens=False, return_offsets_mapping=True)
    f = tok(final, add_special_tokens=False, return_offsets_mapping=True)
    start = len(prompt_ids)
    final_start = start + len(w.input_ids)
    ids = list(prompt_ids) + w.input_ids + f.input_ids + [tok.eos_token_id]
    offsets = {lo:start+i-1 for i,(lo,hi) in enumerate(w.offset_mapping) if hi>lo}
    offsets[len(work)] = final_start-1
    # A position inside one merged token has no separate next-token distribution.
    shape, reused, repeated = decision_sites(work, expression)
    def positions(sites):
        return [(offsets[pos],name) for pos,name in sites if pos in offsets]
    newline = []
    for i,(lo,hi) in enumerate(f.offset_mapping):
        if lo <= len("FINAL: ") and hi>lo:
            newline.append((final_start+i-1, "break:"+final[lo:len("FINAL:")]))
    if (not any(k=="break:" for _,k in newline) or not prompt_ids):
        raise ValueError("Missing final marker prediction site")
    return dict(ids=ids,final_start=final_start,structure=positions(shape),
                reuse=positions(reused),repeat=positions(repeated),newline=newline)


def candidate_ids(tok, newline_keys):
    regex = {"integer_start":r"[ \t]*[0-9]+", "mul":r"[ \t]*[*×][ \t]*",
             "add":r"[ \t]*\+[ \t]*", "sub":r"[ \t]*[-−][ \t]*", "equals":r"[ \t]*=[ \t]*"}
    classes = {k:[] for k in regex}
    ids = sorted(set(tok.get_vocab().values())-set(tok.all_special_ids))
    for at in range(0,len(ids),4096):
        block = ids[at:at+4096]
        for i,piece in zip(block,tok.batch_decode([[j] for j in block],clean_up_tokenization_spaces=False)):
            for kind,pattern in regex.items():
                if re.fullmatch(pattern,piece):
                    classes[kind].append(i)
    if not all(classes.values()):
        raise ValueError("Missing structural token class")
    classes.update({"break:"+k:v for k,v in newline_candidates(tok,newline_keys).items()})
    return classes


def objective(logits, examples, classes, arm):
    """Compute CE and category likelihoods from raw, pre-decoding logits."""
    import torch
    import torch.nn.functional as F

    sw,uw,rw = WEIGHTS[arm]
    final_terms = []
    for i,ex in enumerate(examples):
        at = ex["final_start"]
        labels = torch.as_tensor(ex["ids"][at:],device=logits.device)
        final_terms.append(F.cross_entropy(logits[i,at-1:len(ex["ids"])-1].float(),labels))
    final_ce = torch.stack(final_terms).mean()

    def auxiliary(field,negative):
        total = final_ce.new_zeros(())
        grouped = defaultdict(list)
        for i,ex in enumerate(examples):
            sites = ex[field]
            for at,kind in sites:
                if kind in classes:
                    grouped[kind].append((i,at,len(sites)))
        for kind,sites in grouped.items():
            batch,positions,counts = zip(*sites)
            selected = logits[list(batch),list(positions)].float()
            ids = torch.as_tensor(classes[kind],device=logits.device)
            mass = selected.index_select(-1,ids).logsumexp(-1)-selected.logsumexp(-1)
            costs = -torch.log1p(-mass.exp().clamp(max=1-torch.finfo(torch.float32).eps)) if negative else -mass
            # T64's final-newline UL sums marker sites per question. For the new
            # auxiliaries average over sites per question, including empty rows.
            if field!="newline":
                costs=costs/costs.new_tensor(counts)
            total=total+costs.sum()
        return total/len(examples)

    loss = final_ce + NEWLINE_WEIGHT*auxiliary("newline",True)
    if sw:
        loss=loss+sw*auxiliary("structure",False)
    if uw:
        loss=loss+uw*auxiliary("reuse",False)
    if rw:
        loss=loss+rw*auxiliary("repeat",True)
    return loss
