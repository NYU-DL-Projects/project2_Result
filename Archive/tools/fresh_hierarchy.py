"""Fresh relaxed-trace SFT and outcome-first GRPO. No arithmetic solver."""
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache, partial
import gc
import json
import re
from pathlib import Path
from random import Random
from types import SimpleNamespace

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from chained_equations import NORMALIZE, RELAXED, masked_chain_example, relaxed_trace
from group_recipes import TEMPLATES, allocate_run, recipe, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer

G = 8
STEPS = 374
CAP = 128
REWARD_LEVELS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 1.0)
FINAL_MARKER = re.compile(r"(?im)^\s*FINAL\s*:")


def messages(expression, template=None):
    return [{"role": "user", "content": RELAXED.format(expression=expression)}]


def syntax(text):
    """Tree of operator names and signed literals. Never execute the expression."""
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            return type(node.op).__name__, visit(node.left), visit(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return sign + str(node.operand.value)
        raise ValueError("unsupported expression")
    return visit(ast.parse(text.strip(), mode="eval").body)


def ordered_work_tier(expression, text):
    """Recognize linked inner-then-outer reductions, including written split products.

    Call only on a syntax-validated completion. A model-written number is a symbol:
    it can be carried forward but is never checked against a computed result.
    """
    root, left, right = syntax(expression)
    if isinstance(left, tuple):
        inner, fixed, inner_on_left = left, right, True
    elif isinstance(right, tuple):
        inner, fixed, inner_on_left = right, left, False
    else:
        return 0.2

    def slot(tree):
        if not isinstance(tree, tuple) or tree[0] != root:
            return None
        a, b = tree[1:]
        if b == fixed and (inner_on_left or root != "Sub"):
            return a
        if a == fixed and (not inner_on_left or root != "Sub"):
            return b
        return None

    recognized = {inner}
    if inner[0] == "Mult":
        recognized.add(("Mult", inner[2], inner[1]))
    partials = defaultdict(set)

    split_totals = set()
    split_parts = defaultdict(set)
    target_product = (root == "Sub" and inner_on_left and inner[0] == "Mult"
                      and all(isinstance(x, str) and re.fullmatch(r"[1-9][0-9]", x)
                              for x in inner[1:]))

    def written_origins(tree):
        if inner[0] != "Mult" or not isinstance(tree, tuple) or tree[0] != "Mult":
            return set()
        left, right = tree[1:]
        return {(factor, part) for factor, part in ((left, right), (right, left))
                if factor in inner[1:] and isinstance(part, str)}

    def product_origins(tree):
        return written_origins(tree) | partials.get(tree, set())

    def witnesses(term, position):
        if isinstance(term, str):
            return split_parts.get(term, set())
        # Positions distinguish two written multiplications from one value reused twice.
        return {(factor, (line_number, edge, position)) for factor, _ in written_origins(term)}

    def linked_sum(tree):
        if not target_product or not isinstance(tree, tuple) or tree[0] != "Add":
            return False
        left, right = witnesses(tree[1], "left"), witnesses(tree[2], "right")
        return any(a == b and first != second for a, first in left for b, second in right)

    def is_split_sum(tree):
        if not isinstance(tree, tuple) or tree[0] != "Add":
            return False
        return linked_sum(tree) or any(a == b and p != q for a, p in product_origins(tree[1])
                                       for b, q in product_origins(tree[2]))

    def record_written_step(before, after):
        if isinstance(after, str):
            # Only a sum the model actually wrote can assign a qualifying total.
            linked = linked_sum(before)
            split_totals.discard(after)
            if linked:
                split_totals.add(after)
            if written_origins(before):
                split_parts[after].update(witnesses(before, "product"))
            else:
                split_parts.pop(after, None)
        elif linked_sum(before) and after[0] == "Add":
            # A parallel rewrite binds each stated result to its own product occurrence.
            for index, position in enumerate(("left", "right"), 1):
                term, result = before[index], after[index]
                if isinstance(result, str) and written_origins(term):
                    split_totals.discard(result)
                    split_parts[result].update(witnesses(term, position))

    def reduce_inner(before, after):
        record_written_step(before, after)
        if before in recognized or is_split_sum(before):
            if isinstance(after, str) or is_split_sum(after):
                recognized.add(after)
                return True
            if is_split_sum(before) and isinstance(after, tuple) and after[0] == "Add":
                # A chain can write two partial products side by side and then their two results.
                for old, new in zip(before[1:], after[1:]):
                    if isinstance(new, str):
                        partials[new].update(product_origins(old))
                if is_split_sum(after):
                    recognized.add(after)
                    return True
        origins = product_origins(before)
        if origins and isinstance(after, str):
            partials[after].update(origins)
            return True
        return False

    lines = text.strip().splitlines()
    final = syntax(lines[-1].split(":", 1)[1])
    for line_number, line in enumerate(lines[:-1]):
        sides = [syntax(side) for side in line.translate(NORMALIZE).split("=")]
        for edge, (before, after) in enumerate(zip(sides, sides[1:]), 1):
            start, end = slot(before), slot(after)
            split = linked_sum(start) or start in split_totals
            if (split or isinstance(start, str) and start in recognized) and isinstance(after, str):
                if after == final and line_number == len(lines)-2 and edge == len(sides)-1:
                    return 0.4 if split else 0.3
                return 0.2
            if start is not None and end is not None and reduce_inner(start, end):
                continue
            if not reduce_inner(before, after):
                return 0.2
    return 0.2


def working_tier(expression, completion):
    if not relaxed_trace(completion):
        return 0.1
    try:
        return ordered_work_tier(expression, completion)
    except (ValueError, SyntaxError, RecursionError):
        return 0.2


@lru_cache(maxsize=2048)
def input_operations(expression):
    """The whole course expression and each written operation inside it."""
    root = syntax(expression)
    if not isinstance(root, tuple):
        return frozenset()
    operations = {root}
    operations.update(term for term in root[1:] if isinstance(term, tuple))
    reversed_operations = {(op, right, left) for op, left, right in operations if op in ("Add", "Mult")}
    return frozenset(operations | reversed_operations)


def relevant_equation(expression, line):
    """Recognize a standalone equation that starts from an input operation and ends in an integer."""
    line = line.strip().translate(NORMALIZE)
    if "=" not in line or not re.fullmatch(r"[0-9+*()= \t-]+", line):
        return False
    terms = line.split("=")
    if not re.fullmatch(r"[+-]?[0-9]{1,6}", terms[-1].strip()):
        return False
    try:
        if syntax(terms[0]) not in input_operations(expression):
            return False
        for term in terms[1:-1]:
            syntax(term)
    except (ValueError, SyntaxError, RecursionError):
        return False
    return True


def scalar_reward(expression, completion, gold, arm="hierarchy"):
    answer = parse_answer(completion)
    if answer != INVALID and answer == int(gold):
        return 1.0
    if arm == "reference":
        return 0.0 if answer == INVALID else 0.1
    if arm == "original":
        return 0.0 if answer == INVALID else working_tier(expression, completion)
    lines = completion.strip().splitlines()
    if answer == INVALID:
        if lines and not FINAL_MARKER.search(completion) and relevant_equation(expression, lines[-1]):
            return 0.05
        return 0.0
    tier = working_tier(expression, completion)
    if tier == 0.1 and any(relevant_equation(expression, line) for line in lines[:-1]):
        return 0.15
    return tier


def draws(rows, seed, adapter=None):
    """Yield eight samples per question; never pass a label, template ID or row ID to the model."""
    import torch
    from peft import PeftModel
    from group_model import completion_length, load_model
    from transformers import set_seed
    set_seed(seed)
    model, tok = load_model()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    model.requires_grad_(False)
    set_seed(seed)
    for start in range(0, len(rows), 4):
        if start % 100 == 0 and len(rows) >= 100:
            print(f"Sampling {start}/{len(rows)} training questions", flush=True)
        batch = rows[start:start+4]
        prompts = [tok.apply_chat_template(messages(r["expression"]), tokenize=False,
                   add_generation_prompt=True) for r in batch]
        encoded = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**encoded, do_sample=True, num_beams=1, num_return_sequences=G,
                                 temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=CAP,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        generated = ids[:, encoded.input_ids.shape[1]:]
        for i, text in enumerate(tok.batch_decode(generated, skip_special_tokens=True)):
            r = batch[i//G]
            _, finished = completion_length(generated[i].tolist(), {tok.eos_token_id})
            yield r, dict(id=r["id"], draw=i%G, text=text, finished=finished)


def collect(eligible, out):
    accepted = defaultdict(dict)
    rng = Random(SEED)
    counts = Counter()
    with out.open("x") as log:
        for row, item in draws(eligible, SEED):
            log.write(json.dumps(item)+"\n")
            text = item["text"]
            if item["finished"] and parse_answer(text) == int(row["answer"]) and relaxed_trace(text):
                # Reservoir sampling gives every qualifying draw for an ID equal probability.
                key = row["id"]
                counts[key] += 1
                if rng.randrange(counts[key]) == 0:
                    accepted[template_of(row["expression"])][key] = item
    return accepted


def written_split(expression, text):
    """Surface signature only. Accept two distinct multipliers sharing an input factor and a plus."""
    factors = expression.split()[:3:2]
    work = re.split(r"(?im)^\s*FINAL\s*:",text, maxsplit=1)[0].translate(NORMALIZE)
    if "+" not in work:
        return False
    for factor in factors:
        partners = set(re.findall(rf"(?<!\d){factor}\s*\*\s*(\d+)(?!\d)",work))
        partners.update(re.findall(rf"(?<!\d)(\d+)\s*\*\s*{factor}(?!\d)",work))
        if len(partners) >= 2:
            return True
    return False


def probe(rows, adapter, logs, name):
    counts = Counter()
    any_split, any_joint, any_correct = set(), set(), set()
    linked_ids, linked_correct_ids = set(), set()
    with (logs / (name+"-probe.jsonl")).open("x") as stream:
        for row, item in draws(rows, SEED + 1, adapter):
            split = written_split(row["expression"],item["text"])
            hit = parse_answer(item["text"]) == int(row["answer"])
            linked = working_tier(row["expression"], item["text"]) == 0.4
            if linked:
                linked_ids.add(row["id"])
                if hit:
                    linked_correct_ids.add(row["id"])
            counts.update(linked_split=int(linked), linked_split_and_correct=int(linked and hit))
            counts.update(draws=1, written_split=int(split), correct=int(hit), split_and_correct=int(split and hit))
            if split:
                any_split.add(row["id"])
            if hit:
                any_correct.add(row["id"])
            if split and hit:
                any_joint.add(row["id"])
            stream.write(json.dumps(dict(**item,split_signature=split,linked_split=linked,correct=hit))+"\n")
    return dict(counts, expressions=len(rows), expressions_with_split=len(any_split),
                expressions_with_correct=len(any_correct), expressions_with_split_and_correct=len(any_joint),
                expressions_with_linked_split=len(linked_ids), expressions_with_linked_split_and_correct=len(linked_correct_ids))


def training_reward_probe(rows, adapter, logs, sft_ids):
    """Score the frozen SFT adapter on the same G8 draws under both reward functions."""
    summary = {}
    group = []
    groups_done = 0
    with (logs / "sft-training-draws.jsonl").open("x") as stream:
        for row, item in draws(rows, SEED + 1, adapter):
            if row["id"] != rows[groups_done]["id"] or item["draw"] != len(group):
                raise ValueError("Unexpected training question or draw order")
            expr, text, gold = row["expression"], item["text"], row["answer"]
            hierarchy = scalar_reward(expr, text, gold)
            reference = scalar_reward(expr, text, gold, "reference")
            linked = hierarchy == 0.4 or (hierarchy == 1 and working_tier(expr, text) == 0.4)
            group.append((hierarchy, reference, linked))
            stream.write(json.dumps(dict(**item, hierarchy=hierarchy, reference=reference,
                                         linked_products=linked)) + "\n")
            if len(group) != G:
                continue
            rewards, base, links = zip(*group)
            wrong = {v for v in rewards if v < 1}
            bare_wrong = {v for v in base if v < 1}
            for key in ("all", template_of(expr), "SFT demonstration" if row["id"] in sft_ids else "other training"):
                if key not in summary:
                    summary[key] = dict(groups=0, draws=0, hierarchy_mixed=0, reference_mixed=0,
                                        newly_mixed=0, all_wrong=0, all_wrong_newly_mixed=0,
                                        ranks_wrong_beyond_reference=0, groups_with_04=0,
                                        groups_04_changes_ranking=0, linked_correct=0,
                                        tiers={str(value): 0 for value in REWARD_LEVELS})
                entry = summary[key]
                entry["groups"] += 1
                entry["draws"] += G
                entry["hierarchy_mixed"] += len(set(rewards)) > 1
                entry["reference_mixed"] += len(set(base)) > 1
                newly_mixed = len(set(rewards)) > 1 and len(set(base)) == 1
                entry["newly_mixed"] += newly_mixed
                entry["all_wrong"] += 1.0 not in rewards
                entry["all_wrong_newly_mixed"] += newly_mixed and 1.0 not in rewards
                entry["ranks_wrong_beyond_reference"] += len(wrong) > len(bare_wrong)
                entry["groups_with_04"] += 0.4 in rewards
                entry["groups_04_changes_ranking"] += 0.4 in wrong and 0.3 in wrong
                entry["linked_correct"] += sum(v == 1.0 and linked for v, linked in zip(rewards, links))
                for value in rewards:
                    entry["tiers"][str(value)] += 1
            group.clear()
            groups_done += 1
    if group or groups_done != len(rows):
        raise ValueError("Incomplete frozen-adapter training probe")
    return summary


def balanced(accepted):
    pools = [list(accepted.get(t, {}).values()) for t in TEMPLATES]
    n = min(100, *(len(pool) for pool in pools))
    if n < 30:
        raise ValueError("Insufficient fresh demonstrations: fewer than 30 distinct expressions in a template")
    rng = Random(SEED)
    selected = [item for pool in pools for item in rng.sample(pool, n)]
    rng.shuffle(selected)
    return selected


def run(kit, include_reference=False, compare_t56=False, sft_probe_only=False):
    import baseline
    import torch
    from datasets import Dataset
    from group_model import build_adapter, load_model, save_adapter, sft_batch, predict, full_chunks
    from huggingface_hub import snapshot_download
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Select one NVIDIA L4")
    root = drive_results()
    baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                                       allow_patterns=["*.safetensors", "*.json", "merges.txt"])
    cfg = allocate_run(root/"configs", "C_sft-grpo", "T63", "T58", notebook_feature="fresh-hierarchy")
    rid = cfg.name
    Path("/content/t61-run-id.txt").write_text(rid)
    logs = root/"logs"/rid
    logs.mkdir(parents=True)
    checkpoints = root/"checkpoints"/rid
    evals = root/"evaluations"
    state = dict(run_id=rid, source_checkpoint=None, collection_adapter=None, prompt=RELAXED,
                 seed=SEED, base_revision=BASE_REVISION, gpu=torch.cuda.get_device_name(),
                 hierarchy_reward="relevant-equation", hierarchy_levels=REWARD_LEVELS,
                 sft_probe_only=sft_probe_only, include_reference=include_reference, compare_t56=compare_t56, settings=dict(draws=G, temperature=1.0, max_tokens=CAP, sft_epochs=2,
                               sft_lr=1.5e-5, steps=STEPS, grpo_lr=3e-5, beta=0, loss_type="bnpo"),
                 fit={}, metrics={}, selected={})

    def status(stage):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(cfg/"run.json",state)
        print(rid, stage, flush=True)

    rows = read_rows(kit/"train.csv")
    train_ids = set(training_pool(rows,"standard"))
    eligible = [r for r in rows if r["id"] in train_ids]
    if len(eligible) != 1500 or train_ids.intersection(r["id"] for r in split_rows(kit,"holdout")):
        raise ValueError("Unexpected training split")
    write_json(cfg/"training_ids.json",sorted(train_ids))
    by_id = {r["id"]:r for r in eligible}

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    def fit_sft(examples):
        set_seed(SEED)
        base, tok = load_model()
        model, count = build_adapter(base, recipe("T35"), None)
        if count != 549888:
            raise ValueError("Unexpected fresh LoRA size")
        model.config.use_cache = False
        data = [masked_chain_example(tok,by_id[e["id"]]["expression"],e["text"]) for e in examples]
        trainer = Trainer(model=model, args=TrainingArguments(**dict(common_args(), output_dir="/content/t61-sft"), num_train_epochs=2,
                     learning_rate=1.5e-5, per_device_train_batch_size=8, optim="adamw_torch",
                     remove_unused_columns=False), train_dataset=data,
                     data_collator=partial(sft_batch,pad_id=tok.pad_token_id))
        result = trainer.train()
        save_adapter(model,tok,checkpoints/"sft")
        write_json(logs/"sft-history.json",trainer.state.log_history)
        state["fit"]["sft"] = dict(parameters=count, steps=trainer.state.global_step, metrics=result.metrics,
                                   hashes=adapter_hashes(checkpoints/"sft"))

    def evaluate(arm, step, split, path):
        out = evals/split/rid/arm/step/"predictions.csv"
        predict(SimpleNamespace(dtype="auto",kit=kit,adapter=path,split=split,prompt="relaxed",
                                output=out,max_new_tokens=CAP),render_prompt=messages)
        m = audit_predictions(kit,split,out)
        write_json(out.with_name("metrics.json"),m)
        state["metrics"].setdefault(split,{}).setdefault(arm,{})[step] = m
        status(f"{split} {arm}/{step}: {m['all']['correct']}/300")
        release()
        return m["all"]["correct"]

    def fit_grpo(arm):
        set_seed(SEED)
        if adapter_hashes(checkpoints/"sft") != state["fit"]["sft"]["hashes"]:
            raise ValueError("Shared SFT checkpoint differs")
        base, tok = load_model()
        model, count = build_adapter(base,recipe("T35"),checkpoints/"sft")
        if count != 549888:
            raise ValueError("Unexpected GRPO adapter size")
        model.config.use_cache = False
        records = 0
        def reward(completions, expression, answer, **kwargs):
            nonlocal records
            values = [scalar_reward(q,c[0]["content"],y,arm) for q,c,y in zip(expression,completions,answer,strict=True)]
            with (logs/(arm+"-groups.jsonl")).open("a") as stream:
                for i in range(0,len(values),G):
                    q = expression[i:i+G]
                    if len(q)!=G or len(set(q))!=1:
                        raise ValueError("Misaligned rollout group")
                    group = values[i:i+G]
                    stream.write(json.dumps(dict(expression=q[0],rewards=group))+"\n")
                    records += 1
            return values

        class Save(TrainerCallback):
            def on_step_end(self,args,state,control,**kwargs):
                if state.global_step % 25 == 0 or state.global_step == STEPS:
                    save_adapter(model,tok,checkpoints/arm/f"step-{state.global_step:04d}")
                    print(arm, "saved", state.global_step, flush=True)

        data = Dataset.from_list([dict(prompt=messages(r["expression"]), expression=r["expression"],
                                       answer=int(r["answer"])) for r in eligible])
        args = GRPOConfig(**dict(common_args(), output_dir="/content/t61-"+arm), per_device_train_batch_size=16, gradient_accumulation_steps=4,
                        learning_rate=3e-5,max_steps=STEPS,optim="adamw_torch",lr_scheduler_type="linear",
                        num_generations=G,temperature=1.0,top_p=1.0,top_k=None,beta=0,
                        max_prompt_length=256,max_completion_length=CAP,loss_type="bnpo",epsilon_high=0.28,
                        scale_rewards=True,mask_truncated_completions=False,num_iterations=1,use_vllm=False,
                        remove_unused_columns=False)
        trainer = full_chunks(GRPOTrainer,SEED)(model=model, args=args, processing_class=tok,
                        reward_funcs=reward, train_dataset=data, callbacks=[Save()])
        result = trainer.train()
        if trainer.state.global_step != STEPS or records != STEPS*8:
            raise RuntimeError("Incomplete GRPO budget")
        write_json(logs/(arm+"-history.json"),trainer.state.log_history)
        state["fit"][arm] = dict(parameters=count,steps=trainer.state.global_step,groups=records,metrics=result.metrics)

    probe_rows = [r for r in split_rows(kit,"holdout") if template_of(r["expression"]) == "DD * DD - DD"]
    if len(probe_rows) != 50:
        raise ValueError("Unexpected multiply–subtract probe")
    state["probe"] = {}
    def measure(name, adapter):
        status("sampling development holdout "+name)
        state["probe"][name] = probe(probe_rows,adapter,logs,name)
        release()
        status("scored sampling probe "+name)

    try:
        if not sft_probe_only:
            measure("frozen-base",None)
        if compare_t56:
            old = root/"checkpoints"/"12-05-17-30_C_sft-grpo-T56-fromT48-equations"/"step-0100"
            if adapter_hashes(old)["adapter_model.safetensors"] != "7bed763c9bb06d2cdbbf7daa5986933be02c5c331636ab20e2757980fcbe227f":
                raise ValueError("Wrong evaluation-only T56 checkpoint")
            measure("frozen-t56",old)
        status("collecting from the untouched course base")
        accepted = collect(eligible,logs/"base-draws.jsonl")
        release()
        state["coverage"] = {t:len(accepted[t]) for t in TEMPLATES}
        status("checking demonstration coverage")
        examples = balanced(accepted)
        write_json(cfg/"sft-examples.json",examples)
        hard_examples = [(by_id[e["id"]]["expression"], e["text"]) for e in examples
                         if template_of(by_id[e["id"]]["expression"]) == "DD * DD - DD"]
        state["sft_multiply_subtract_mix"] = dict(total=len(hard_examples),
                 written_split=sum(written_split(q,t) for q,t in hard_examples))
        status("training fresh SFT")
        fit_sft(examples)
        release()
        if sft_probe_only:
            status("sampling frozen SFT on eligible training questions")
            sft = checkpoints/"sft"
            before = state["fit"]["sft"]["hashes"]
            if adapter_hashes(sft) != before:
                raise ValueError("SFT checkpoint mismatch before training-set probe")
            summary = training_reward_probe(eligible, sft, logs, {item["id"] for item in examples})
            if adapter_hashes(sft) != before:
                raise ValueError("SFT checkpoint changed during training-set probe")
            state["training_reward_probe"] = summary
            write_json(logs/"sft-training-rewards.json", summary)
            status("complete: frozen SFT training probe, zero GRPO updates")
            return
        measure("sft",checkpoints/"sft")
        evaluate("sft","endpoint","holdout",checkpoints/"sft")
        # T45 already has a verified 298/300 on L4. Another distinct 297+ triggers the stop.
        if evaluate("sft","endpoint","validation",checkpoints/"sft") >= 297:
            status("paused for official validation record review")
            return
        arms = ("hierarchy", "reference") if include_reference else ("hierarchy",)
        for arm in arms:
            status("training "+arm)
            fit_grpo(arm)
            release()
            candidates = sorted((checkpoints/arm).glob("step-*"))
            expected = list(range(25,STEPS+1,25))+[STEPS]
            if [int(p.name[5:]) for p in candidates]!=expected:
                raise ValueError("Incomplete checkpoint sweep")
            scores = [(evaluate(arm,p.name,"holdout",p),p.name) for p in candidates]
            _,step = max(scores)
            state["selected"][arm] = step
            measure(arm,checkpoints/arm/step)
            if evaluate(arm,step,"validation",checkpoints/arm/step) >= 297:
                status("paused for official validation record review")
                return
        status("complete")
    except Exception as exc:
        state["error"] = repr(exc)
        status("failed")
        raise

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("kit", type=Path)
    parser.add_argument("--with-reference", action="store_true")
    parser.add_argument("--compare-t56", action="store_true")
    parser.add_argument("--sft-probe-only", action="store_true")
    args = parser.parse_args()
    run(args.kit, args.with_reference, args.compare_t56, args.sft_probe_only)
