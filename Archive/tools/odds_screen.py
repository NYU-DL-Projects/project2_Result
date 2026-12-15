"""Test the T85 reward on fresh, frozen-checkpoint draws before starting GRPO."""
import json
from random import Random

from branch_odds import BranchOdds
from group_recipes import TEMPLATES, template_of
from reward_screen import compare_group, summarize


def screen(adapter, rows, messages, rewards, log, *, policy_type=BranchOdds):
    eligible = [r for r in rows if template_of(r["expression"]) == TEMPLATES[-1]
                and r["expression"].split()[2][-1] != "0"]
    selected = Random(8502).sample(eligible, 16)
    result = sample_groups(adapter, selected, messages, rewards, log / "frozen-screen.jsonl", policy_type=policy_type)
    result["passed"] = result["meaningful_groups"] >= 4 and result["exact_priority_violations"] == 0
    return result


def sample_groups(adapter, selected, messages, rewards, path, *, policy_type=BranchOdds, batch_seed=None, store_sampled_tokens=False):
    import group_model
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig, LogitsProcessorList, set_seed

    base, tok = group_model.load_model()
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
    model.requires_grad_(False)
    ends = model.generation_config.eos_token_id
    config = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=None,
                              repetition_penalty=1.0, max_new_tokens=128, num_return_sequences=8,
                              eos_token_id=ends, pad_token_id=tok.pad_token_id)
    policy = policy_type(tok, strength=2.5, temperature=8.0)
    control, candidate = rewards.values()
    groups = []
    set_seed(8513)
    with path.open("x") as stream, torch.inference_mode():
        for start in range(0, len(selected), 2):
            if batch_seed is not None:
                set_seed(batch_seed + start)
            batch = selected[start:start+2]
            prompts = [tok.apply_chat_template(messages(row["expression"]), tokenize=False,
                                               add_generation_prompt=True) for row in batch]
            inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            width = inputs.input_ids.shape[1]
            def guidance(input_ids, scores):
                return policy.processor([True] * len(input_ids), width, input_ids, scores)
            outputs = model.generate(**inputs, generation_config=config, use_cache=True,
                                     logits_processor=LogitsProcessorList([guidance]))
            decoded = tok.batch_decode(outputs[:, width:], skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
            for i, row in enumerate(batch):
                texts = decoded[i*8:(i+1)*8]
                comparison = compare_group(row["expression"], texts, int(row["answer"]), control, candidate)
                groups.append(comparison)
                record = dict(expression=row["expression"], texts=texts, **comparison)
                if store_sampled_tokens:
                    eos = {ends} if isinstance(ends, int) else set(ends)
                    sampled = outputs[8*i:8*(i+1),width:].tolist()
                    record["sampled_ids"] = [seq[:next((j+1 for j,t in enumerate(seq) if t in eos),len(seq))]
                                             for seq in sampled]
                stream.write(json.dumps(record) + "\n")
            stream.flush()
    summary = summarize(groups)
    summary.update(seed=8513, branch_sampling=policy.audit)
    if batch_seed is not None:
        summary["per_batch_seed"] = batch_seed
    return summary
