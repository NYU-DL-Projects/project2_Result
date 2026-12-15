"""Matched on-policy GRPO with variable group sizes and equal question weight."""
from functools import partial
import json
from time import monotonic

from adaptive_final_credit import distance_offsets, needs_retry
from group_model import build_adapter, completion_length, load_model, save_adapter
from group_recipes import TEMPLATES, recipe, template_of
from linked_outcome import digit_suffix
from mixed_opening import MixedOpening
from opening_signal import split_premium
from reward import parse_answer
from soft_gate_pilot import adapter_hashes
from written_digit_forks import fork_positions


def draw(model, tok, policy, rows, messages, seed):
    import torch
    from transformers import GenerationConfig, LogitsProcessorList, set_seed
    set_seed(seed)
    prompt_text = [tok.apply_chat_template(messages(r["expression"]), tokenize=False,
                                           add_generation_prompt=True) for r in rows]
    batch = tok(prompt_text, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    width = batch.input_ids.shape[1]
    enabled = [template_of(r["expression"]) == TEMPLATES[-1] and
               not r["expression"].split()[2].endswith("0") for r in rows for _ in range(8)]
    def opening(ids, scores):
        return policy.processor(enabled, width, ids, scores)
    end = model.generation_config.eos_token_id
    config = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=None,
                              repetition_penalty=1., max_new_tokens=128, num_return_sequences=8,
                              eos_token_id=end, pad_token_id=tok.pad_token_id)
    model.eval()
    with torch.no_grad():
        generated = model.generate(**batch, generation_config=config, use_cache=True,
                                   logits_processor=LogitsProcessorList([opening]))[:, width:].tolist()
    ends = {end} if isinstance(end, int) else set(end)
    groups = []
    for i, row in enumerate(rows):
        seqs = [s[:completion_length(s, ends)[0]] for s in generated[i*8:i*8+8]]
        prompt = batch.input_ids[i][batch.attention_mask[i].bool()].tolist()
        texts = tok.batch_decode(seqs, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        groups.append(dict(prompt=prompt, ids=seqs, texts=texts))
    return groups


def collect(model, tok, policy, rows, messages, seed):
    groups = draw(model, tok, policy, rows, messages, seed)
    indices = [i for i, (g, r) in enumerate(zip(groups, rows, strict=True))
               if needs_retry(g["texts"], int(r["answer"]))]
    if indices:
        retries = draw(model, tok, policy, [rows[i] for i in indices], messages, seed + 1)
        for i, extra in zip(indices, retries, strict=True):
            if extra["prompt"] != groups[i]["prompt"]:
                raise ValueError("Retry changed the prompt")
            for key in ("ids", "texts"):
                groups[i][key].extend(extra[key])
    return groups


def prepare_group(group, row, use_distance):
    import torch
    q, label = row["expression"], int(row["answer"])
    texts = group["texts"]
    rewards = [split_premium(q,t,label) for t in texts]
    hits = sum(parse_answer(t) == label for t in texts)
    raw = torch.tensor(rewards, dtype=torch.float32)
    scale = 1.0 if 0 < hits < len(texts) else 0.25
    base = (raw - raw.mean()) / (raw.std() + 1e-4) * scale
    offsets = distance_offsets(q, texts, label)
    advantage = base + torch.tensor(offsets) if use_distance else base
    delta, _, forks = fork_positions(q, texts, label, group_size=len(texts))
    record = dict(expression=q, texts=texts, rewards=rewards, exact=hits, draws=len(texts),
                  group_weight=scale, distance_offsets=offsets, advantages=advantage.tolist(),
                  distance_applied=use_distance and any(offsets))
    return record, advantage, delta, forks


def backward_group(model, tok, policy, group, row, prepared, digit_ids, equals_ids):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from trl.trainer.utils import selective_log_softmax
    record, advantages, delta, forks = prepared
    device = model.device
    prompt = torch.tensor(group["prompt"], device=device)
    q = row["expression"]
    enabled = template_of(q) == TEMPLATES[-1] and not q.split()[2].endswith("0")
    total_tokens = sum(map(len, group["ids"]))
    for start in range(0, len(record["texts"]), 4):
        sequences = [torch.tensor(s, device=device) for s in group["ids"][start:start+4]]
        completion = pad_sequence(sequences, batch_first=True, padding_value=tok.pad_token_id)
        n, width = completion.shape
        mask = torch.arange(width,device=device)[None,:] < torch.tensor(
            [len(s) for s in sequences], device=device)[:,None]
        full = torch.cat((prompt.expand(n,-1), completion),dim=1)
        attention = torch.cat((torch.ones_like(full[:,:len(prompt)]), mask.long()),dim=1)
        logits = model(input_ids=full, attention_mask=attention, use_cache=False,
                       logits_to_keep=width+1).logits[:,:-1,:]
        ordinary = selective_log_softmax(logits, completion)
        policy.replay_native = torch.arange(start,start+n,device=device) % 8 >= 4
        logps = policy.logps(logits, completion, ordinary, [enabled]*n)
        weights = advantages[start:start+n].to(device)[:,None].expand(n,width).clone()
        digit_mask = digit_suffix(completion,mask,digit_ids,equals_ids)
        for j in range(n):
            i = start + j
            if forks[i]:
                positions = digit_mask[j].nonzero().flatten()
                expected = [int(c) for c in record["texts"][i].partition("=")[2] if c in "0123456789"]
                if len(expected)!=len(positions) or not torch.equal(
                        completion[j,positions], digit_ids[digit_ids.new_tensor(expected)]):
                    raise ValueError("Fork positions differ from sampled tokens")
                weights[j,positions[forks[i]]] += 8. * delta[i] / len(forks[i])
        # One on-policy gradient, no KL. BNPO within-question; four equally weighted questions/update.
        loss = -(logps.float() * weights * mask).sum() / (4 * total_tokens)
        loss.backward()
    policy.replay_native = None


def train_adaptive(source, endpoint, rows, log, report, correct_work_reward, *, updates,
                   render_prompt, train_seed, max_prompt_length, reward_fn, trainer_wrapper, scheduled_questions):
    import torch
    from transformers import get_linear_schedule_with_warmup, set_seed
    set_seed(train_seed)
    base, tok = load_model()
    model, count = build_adapter(base, recipe("T35"), source)
    if count != 549888 or len(scheduled_questions) != updates:
        raise ValueError("Unexpected adapter or update count")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.)
    scheduler = get_linear_schedule_with_warmup(optimizer,0,updates)
    policy = MixedOpening(tok, strength=2.5, temperature=8., decision_weight=16.)
    digits = torch.tensor([tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)],device=model.device)
    equals = torch.tensor([v for k,v in tok.get_vocab().items() if "=" in k],device=model.device)
    lookup = {r["expression"]:r for r in rows}
    use_distance = log.stem == "capped"
    if log.stem not in ("ordinary","capped"):
        raise ValueError("Unknown adaptive arm")
    start = monotonic()
    with log.open("x") as stream:
        for step, questions in enumerate(scheduled_questions,1):
            if len(questions) != 4:
                raise ValueError("Expected four questions per update")
            selected = [lookup[q] for q in questions]
            groups = collect(model,tok,policy,selected,render_prompt,train_seed+4*step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for g,r in zip(groups,selected,strict=True):
                data = prepare_group(g,r,use_distance)
                backward_group(model,tok,policy,g,r,data,digits,equals)
                stream.write(json.dumps(dict(update=step,**data[0]))+"\n")
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            stream.flush()
            if step % 5 == 0 or step == updates:
                report("training",groups_generated=step*4,gradient_norm=float(norm))
    save_adapter(model,tok,endpoint)
    return dict(seconds=monotonic()-start,parameters=count,updates=updates,hashes=adapter_hashes(endpoint),
                branch_sampling=policy.audit)
