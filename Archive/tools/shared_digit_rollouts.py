"""One frozen rollout batch, with equal-mass GRPO credit compared on identical tokens."""
from collections import Counter
from hashlib import sha256
import json
from time import monotonic

import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_rollouts import collect
from group_model import build_adapter, load_model, save_adapter
from group_recipes import TEMPLATES, recipe, template_of
from linked_outcome import digit_suffix
from mixed_opening import MixedOpening
from opening_signal import split_premium
from reward import parse_answer
from soft_gate_pilot import adapter_hashes
from subtraction_forks import subtraction_forks


def token_batches(model, tok, policy, group):
    from trl.trainer.utils import selective_log_softmax
    device = model.device
    prompt = torch.tensor(group["prompt"], device=device)
    q = group["expression"]
    guided = template_of(q) == TEMPLATES[-1] and not q.split()[2].endswith("0")
    for start in range(0, len(group["ids"]), 4):
        seqs = [torch.tensor(ids, device=device) for ids in group["ids"][start:start+4]]
        ids = pad_sequence(seqs, batch_first=True, padding_value=tok.pad_token_id)
        n, width = ids.shape
        mask = torch.arange(width, device=device)[None, :] < torch.tensor(
            [len(s) for s in seqs], device=device)[:, None]
        sequence = torch.cat((prompt.expand(n, -1), ids), dim=1)
        attention = torch.cat((torch.ones_like(sequence[:, :len(prompt)]), mask.long()), dim=1)
        logits = model(input_ids=sequence, attention_mask=attention, logits_to_keep=width+1,
                       use_cache=False).logits[:, :-1, :]
        ordinary = selective_log_softmax(logits, ids)
        policy.replay_native = torch.arange(start, start+n, device=device) % 8 >= 4
        logps = policy.logps(logits, ids, ordinary, [guided]*n).float()
        yield start, ids, mask, logps
        del logits, ordinary, logps
    policy.replay_native = None


def frozen_groups(adapter, rows, messages, rewards, log):
    base, tok = load_model()
    model, count = build_adapter(base, recipe("T35"), adapter)
    model.eval()
    policy = MixedOpening(tok, strength=2.5)
    counts = Counter()
    path = log / "common-rollouts.jsonl"
    with torch.no_grad(), path.open("x") as stream:
        for i in range(0, len(rows), 4):
            selected = rows[i:i+4]
            groups = collect(model, tok, policy, selected, messages, 104031+4*i)
            for g, r in zip(groups, selected, strict=True):
                q, label = r["expression"], int(r["answer"])
                delta, base_pos, focus_pos, eligible = subtraction_forks(q, g["texts"], label)
                g.update(expression=q, delta=delta, ordinary=base_pos, subtraction=focus_pos,
                         eligible=eligible, behavior_logps=[])
                for _, _, mask, logps in token_batches(model, tok, policy, g):
                    g["behavior_logps"].extend(lp[active].tolist() for lp, active in zip(logps, mask))
                changed = sum(a != b for a,b in zip(base_pos, focus_pos))
                counts.update(groups=1, draws=len(g["ids"]), eligible_groups=int(any(eligible)),
                              changed_groups=int(bool(changed)), changed_draws=changed)
                stream.write(json.dumps(g, allow_nan=False)+"\n")
            stream.flush()
    return dict(passed=True, counts=dict(counts), rollout_sha256=sha256(path.read_bytes()).hexdigest())


def train_shared(source, endpoint, rows, log, report, correct_work_reward, *, updates, render_prompt,
                 train_seed, max_prompt_length, reward_fn, trainer_wrapper, scheduled_questions,
                 arms=("ordinary","subtraction"), branch_arm=None):
    from transformers import get_linear_schedule_with_warmup, set_seed
    set_seed(train_seed)
    base, tok = load_model()
    model, count = build_adapter(base, recipe("T35"), source)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.config.use_cache = False
    model.train()
    policy = MixedOpening(tok, strength=2.5)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, updates)
    digits = torch.tensor([tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)],
                          device=model.device)
    equals = torch.tensor([v for k,v in tok.get_vocab().items() if "=" in k], device=model.device)
    path = log.parent / "common-rollouts.jsonl"
    common = {g["expression"]:g for g in map(json.loads, path.read_text().splitlines())}
    labels = {r["expression"]:int(r["answer"]) for r in rows}
    if set(common) != set(labels) or len(common) != updates*4 or log.stem not in arms:
        raise ValueError("Unmatched training panel or credit rule")
    start_time = monotonic()
    with log.open("x") as stream:
        for step, questions in enumerate(scheduled_questions, 1):
            optimizer.zero_grad(set_to_none=True)
            for q in questions:
                g = common[q]
                texts = g["texts"]
                label = labels[q]
                hits = sum(parse_answer(t) == label for t in texts)
                scores = torch.tensor([reward_fn(q,t,label) for t in texts], dtype=torch.float32)
                scale = 1. if 0 < hits < len(texts) else .25
                advantages = (scores - scores.mean()) / (scores.std()+1e-4) * scale
                n_tokens = sum(map(len, g["ids"]))
                n_clipped = 0
                for start, ids, mask, logps in token_batches(model, tok, policy, g):
                    n, width = ids.shape
                    weights = advantages[start:start+n].to(model.device)[:,None].expand(n,width).clone()
                    suffix = digit_suffix(ids, mask, digits, equals)
                    behavior = torch.zeros_like(logps)
                    for j in range(n):
                        i = start+j
                        behavior[j, mask[j]] = logps.new_tensor(g["behavior_logps"][i])
                        forks = g[log.stem][i]
                        if forks:
                            pos = suffix[j].nonzero().flatten()
                            expected = [int(c) for c in texts[i].partition("=")[2] if c in "0123456789"]
                            if not torch.equal(ids[j,pos], digits[digits.new_tensor(expected)]):
                                raise ValueError("Written and tokenized digit positions differ")
                            weights[j,pos[forks]] += 8*g["delta"][i]/len(forks)
                        if log.stem == branch_arm and (shift := g["branch_shifts"][i]):
                            # Reassign signed credit within the same natural draw. Counterfactual
                            # probes supply final hit rates only and never enter the optimizer.
                            col = len(g["probe"]["prefix"])
                            weights[j,mask[j]] -= shift / len(g["ids"][i])
                            weights[j,col] += shift
                    ratio = torch.exp(torch.where(mask, logps-behavior, 0.))
                    clipped = ratio.clamp(.8, 1.2)
                    n_clipped += int(((clipped != ratio) & mask).sum().item())
                    loss = -(torch.minimum(ratio*weights, clipped*weights)*mask).sum()/(4*n_tokens)
                    loss.backward()
                stream.write(json.dumps(dict(update=step, expression=q, exact=hits, draws=len(texts),
                            group_weight=scale, rewards=scores.tolist(), clipped=n_clipped, tokens=n_tokens,
                            positions=g[log.stem], advantages=advantages.tolist(),
                            **({"product_shifts":g["branch_shifts"] if log.stem == branch_arm else [0.]*len(texts)}
                               if branch_arm else {})))+"\n")
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            stream.flush()
            if step % 5 == 0 or step == updates:
                report("training", groups_generated=step*4, gradient_norm=float(norm))
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-start_time, parameters=count, updates=updates,
                hashes=adapter_hashes(endpoint), rollout_sha256=sha256(path.read_bytes()).hexdigest())
