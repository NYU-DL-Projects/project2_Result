"""Probe model-proposed challengers on greedy errors left unresolved by natural sampling."""
from collections import Counter
from hashlib import sha256
import json
import torch

from explicit_decision_sampling import find_alternative
from explicit_decision_training import behavior
from group_model import build_adapter, load_model
from group_recipes import recipe, template_of, TEMPLATES
from reward import parse_answer

REFERENCE = "12-07-13-15_D_grpo-reward-sampling-T107-fromT106-greedy-decisions"


def accept(counts, templates):
    return (counts["changed_groups"] >= 6 and templates[TEMPLATES[-1]]["changed_groups"] >= 3
            and counts["new_confirmations"] >= 2)


def screen(adapter, rows, messages, rewards, log):
    root = log.parent.parent
    previous = json.loads((root / "configs" / REFERENCE / "run.json").read_bytes())
    source = root / "logs" / REFERENCE / "common-rollouts.jsonl"
    reference_hash = sha256(source.read_bytes()).hexdigest()
    if (previous["stage"] not in ("complete", "screened-out")
            or previous["parent"] != adapter.parent.parent.name
            or previous["source"] != "/".join(adapter.parts[-2:])
            or previous["reward_screen"]["rollout_sha256"] != reference_hash):
        raise ValueError("Frozen source and T107 greedy census must agree")
    base, tok = load_model()
    model, _ = build_adapter(base, recipe("T35"), adapter)
    model.eval()
    totals = Counter()
    by_template = {name: Counter() for name in TEMPLATES}
    path = log / "common-rollouts.jsonl"
    with torch.no_grad(), source.open() as reference, path.open("x") as target:
        for index, (row, line) in enumerate(zip(rows, reference, strict=True)):
            prior = json.loads(line)
            question, label = row["expression"], int(row["answer"])
            if prior["expression"] != question:
                raise ValueError("Training expressions changed order")
            miss = prior["greedy"]["prediction"] != label
            unresolved = miss and not any(prior["branch_shifts"])
            sites, trials, selected = [], [], None
            if miss:
                prompt = tok.apply_chat_template(messages(question), tokenize=True, add_generation_prompt=True)
                if prompt != prior["prompt"]:
                    raise ValueError("Tokenized training prompt changed")
                sites, trials, selected = find_alternative(model, tok, prompt, prior["greedy"], question, label, index)
                if selected:
                    behavior(model, tok, selected)
            hit_counts = next((t["confirmation_counts"] for t in trials if t.get("confirmation_counts") and
                               t["confirmation_counts"][1] - t["confirmation_counts"][0] >= 2), [0, 0])
            sample = dict(expression=question, greedy_miss=miss, unresolved=unresolved,
                          sites=sites, trials=trials, confirmed=selected)
            target.write(json.dumps(sample, allow_nan=False) + "\n")
            confirmed_blocks = sum("confirmation" in t for t in trials)
            counts = dict(groups=1, greedy_misses=miss, unresolved=unresolved, probed=bool(trials),
                          pairs=len(trials), discovery_passes=confirmed_blocks,
                          draws=8*(len(trials)+confirmed_blocks), changed_groups=selected is not None,
                          new_confirmations=unresolved and selected is not None,
                          positive=sum(hit_counts) if selected else 0,
                          negative=8-sum(hit_counts) if selected else 0)
            totals.update(counts)
            by_template[template_of(question)].update(counts)
            if miss:
                target.flush()
                print("Alternative digit probe", dict(totals), flush=True)
    return dict(passed=accept(totals, by_template), counts=dict(totals),
                by_template={name:dict(counts) for name,counts in by_template.items()},
                source_rollout_sha256=reference_hash, rollout_sha256=sha256(path.read_bytes()).hexdigest())
