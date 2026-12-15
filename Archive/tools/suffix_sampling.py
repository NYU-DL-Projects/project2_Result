"""Compare two first-product suffixes during frozen T67 sampling on the Q21 train panel."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from first_product import FirstProduct
from fresh_hierarchy import messages as parent_messages
from group_recipes import allocate_run, CONDITIONAL_PROMPT, prompt_for, TEMPLATES, template_of
from group_workflow import drive_results, read_rows, split_rows, write_json
from layout_sampling import Q21, T76, read_records, THRESHOLD, is_direct, matched_controls, summarize
from place_value import linked_styles
from reward import INVALID, parse_answer
from soft_gate_pilot import BASE_REVISION, adapter_hashes
from split_trial import PARENT, SOURCE, T66, WEIGHT, eligible_questions
from staged_rollouts import SEED, DRAW_COUNT, STAGES, conversation

ARMS = ("free-digit", "trailing-zero")
FEATURE = "first-suffix"
FREE_PROMPTS = ("original", "conditional")

def free_messages(expression, arm):
    if arm == "original":
        return parent_messages(expression)
    if arm == "conditional":
        return prompt_for(expression, CONDITIONAL_PROMPT)
    raise ValueError(f"Unknown free-decoding arm {arm}")

def holdout_scores(rows, records):
    if len(rows) != 300 or [r["id"] for r in rows] != [r["id"] for r in records]:
        raise ValueError("Holdout IDs changed")
    scores = {t: dict(n=0, exact=0, invalid=0, capped=0, linked_correct=0) for t in TEMPLATES}
    for q, r in zip(rows, records, strict=True):
        pred = parse_answer(r["completion"])
        if pred != r["prediction"]:
            raise ValueError("Inconsistent final parser")
        group = scores[template_of(q["expression"])]
        group["n"] += 1
        group["exact"] += pred == int(q["answer"])
        group["invalid"] += pred == INVALID
        group["capped"] += not r["finished"]
        group["linked_correct"] += bool(pred == int(q["answer"]) and linked_styles(q["expression"], r["completion"]))
    if any(v["n"] != 50 for v in scores.values()):
        raise ValueError("Expected 50 questions per expression type")
    return scores

def subset(expression):
    return all(not x.endswith("0") for x in expression.split(" - ")[0].split(" * "))

def score(arm, records, labels):
    if arm == "unrestricted":
        full, eligible = summarize(records, labels, False)
        subset_rows = [r for r in records if subset(r["expression"])]
        subset_labels = {q: y for q, y in labels.items() if subset(q)}
        smaller, _ = summarize(subset_rows, subset_labels, False)
        return {"all": full, "neither_ends_zero": smaller}, eligible
    pattern = re.compile(r"^[0-9]+ \* [1-9]" + ("0" if arm == "trailing-zero" else "[0-9]") + r" = ")
    for row in records:
        if not pattern.match(row["completion"]) and (row["finished"] or " = " in row["completion"]):
            raise ValueError("First operand field constraint violated")
    full, eligible = summarize(records, labels, False)
    smaller, _ = summarize([r for r in records if subset(r["expression"])],
                           {q:y for q,y in labels.items() if subset(q)}, False)
    return {"all":full, "neither_ends_zero":smaller}, eligible

HISTORICAL_PROMPTS = ("split-first", "split-either", "verbal-zero", "equations-only")

TWO_WAY_PROMPT = """Calculate {expression}. Use standard order of operations and keep your working concise.

When multiplying two two-digit numbers, calculate the product two ways: multiply directly, then split the second factor into tens and ones, multiply each part, and add the partial products. If the two products agree, use that value. If they disagree, recalculate both once. If they still disagree, or there is too little room for another attempt, use the most recent completed split-and-add product.

Use the chosen product to finish every remaining operation in the original expression. Write exactly one final line in the form FINAL: <integer>."""

Q21_PRODUCT_CHECK = (
    'As a check, also write the direct multiplication of the two original factors and compare its result with your split-and-add result. If they agree, use the common product. If they disagree, recalculate both ways once and compare again. If they still disagree, or there is too little room to finish the retry, use your most recent completed split-and-add result.'
)

def experiment_prompt(expression, change):
    if change == "two-way":
        return [dict(role="user", content=TWO_WAY_PROMPT.replace("{expression}", expression))]
    if change in ("relaxed-q21", "product-line", "q21-check"):
        opening, marker, _ = parent_messages(expression)[0]["content"].partition(" To multiply two two-digit numbers,")
        if not marker:
            raise ValueError("The original relaxed prompt has changed")
        if change == "product-line":
            guidance = ("When calculating a product of two two-digit numbers, split the second number into tens and ones. "
                        "Write one equation for each partial product, then add the two products.")
            return [dict(role="user", content=opening + " " + guidance)]
        guidance = "When doing mixed multiplication-then-subtraction calculation, return all of the requested steps in one answer."
        stages = (*STAGES[:-1], Q21_PRODUCT_CHECK, STAGES[-1]) if change == "q21-check" else STAGES
        return [dict(role="user", content="\n".join((opening, guidance, *stages)))]
    if change in ("split-first", "split-either"):
        from split_trial import PROMPTS
        key = change.removeprefix("split-")
        return [dict(role="user", content=PROMPTS[key].format(expression=expression))]
    if change == "verbal-zero":
        from trailing_zero import PROMPT
        return [dict(role="user", content=PROMPT.format(expression=expression))]
    if change == "equations-only":
        from partial_pilot import messages
        return messages(expression)
    if change == "conditional":
        return free_messages(expression, "conditional")
    if change=="fixed-prompt":
        return parent_messages(expression)
    if change=="":
        return conversation(expression,[],"onepass")
    raise ValueError("Unknown Q24 variant")

def control_pairs(root, labels, eligible, panels, change=""):
    direct = {}
    def add(records, source, arm):
        for row in records:
            q, text = row["expression"], row["completion"]
            if q in eligible and q not in direct and row["finished"] and parse_answer(text) == labels[q] and is_direct(q,text) and not linked_styles(q,text):
                direct[q] = dict(source=source,arm=arm,draw=row["draw"],completion=text)
    if change == "free-prompts":
        add(panels["conditional"], "this run", "conditional")
        return [dict(expression=q, split=eligible[q], direct=direct[q]) for q in sorted(direct)]
    for arm in ARMS:
        add(panels[arm], "this run", arm)
    if change == "relaxed-q21":
        add(panels["unrestricted"], "this run", "unrestricted")
        return [dict(expression=q, split=eligible[q], direct=direct[q]) for q in sorted(direct)]
    if change in HISTORICAL_PROMPTS:
        # Both panels use the identical historical prompt and frozen adapter.
        return [dict(expression=q, split=eligible[q], direct=direct[q]) for q in sorted(direct)]
    if change == "conditional":
        matches = list((root/"configs").glob("*_D_grpo-reward-sampling-Q24-fromT67-first-suffix-free-prompts/run.json"))
        if len(matches) != 1:
            raise ValueError("Expected the completed unrestricted Q24 comparison")
        prior = json.loads(matches[0].read_bytes())
        if (prior["stage"] != "complete" or prior["prompts"]["conditional"] != experiment_prompt("{expression}", change)[0]["content"]
                or prior["source_hashes"]["adapter_model.safetensors"] != WEIGHT):
            raise ValueError("Direct controls must share checkpoint and conditional prompt")
        prior_id = prior["run_id"]
        add(read_records(root/"evaluations/train"/prior_id/"conditional.jsonl"), prior_id, "conditional")
        return [dict(expression=q, split=eligible[q], direct=direct[q]) for q in sorted(direct)]
    if change=="fixed-prompt":
        ref = json.loads((root/"configs"/T76/"run.json").read_bytes())
        fixed = parent_messages("{expression}")[0]["content"]
        if ref["prompts"]["second"]!=fixed or ref["source_hashes"]["adapter_model.safetensors"]!=WEIGHT:
            raise ValueError("Historical direct controls must use the same weights and prompt")
        add(read_records(root/"evaluations/train"/T76/"second.jsonl"),T76,"second")
    else:
        missing = {q:r for q,r in eligible.items() if q not in direct}
        direct.update({p["expression"]:p["direct"] for p in matched_controls(root, labels, missing)})
    return [dict(expression=q,split=eligible[q],direct=direct[q]) for q in sorted(direct)]

def greedy_prompt_replay(kit, change):
    import group_model, torch
    from types import SimpleNamespace
    from huggingface_hub import snapshot_download

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Select the project L4")
    root = drive_results()
    cfg = root / "configs"
    stem = "*_D_grpo-reward-sampling-Q24-fromT67-first-suffix-"
    if any(cfg.glob(stem + change + "/run.json")):
        raise FileExistsError("Inspect the existing greedy replay before restarting")
    prior_path, = cfg.glob(stem + "free-prompts/run.json")
    prior = json.loads(prior_path.read_bytes())
    variant = "relaxed-q21" if change == "free-q21" else change
    prompt = experiment_prompt("{expression}", variant)[0]["content"]
    source = root / "checkpoints" / PARENT / SOURCE
    hashes = adapter_hashes(source)
    if prior["stage"] != "complete" or prior["prompts"]["original"] != parent_messages("{expression}")[0]["content"]:
        raise ValueError("Expected completed original-prompt reference run")
    if hashes != prior["source_hashes"] or hashes["adapter_model.safetensors"] != WEIGHT:
        raise ValueError("The frozen source differs")
    evidence = {}
    reference = prior["run_id"]
    if change in ("two-way", "q21-check"):
        baseline_path, = cfg.glob(stem + "free-q21/run.json")
        baseline = json.loads(baseline_path.read_bytes())
        if (baseline["stage"] != "complete" or baseline["source_hashes"] != hashes
                or baseline["prompt"] != experiment_prompt("{expression}", "relaxed-q21")[0]["content"]
                or baseline["base_revision"] != BASE_REVISION):
            raise ValueError("Expected the completed corrected Q21 comparison with identical weights")
        reference_ids = json.loads((baseline_path.parent / "questions.json").read_bytes())["holdout"]
        if reference_ids != json.loads((prior_path.parent / "questions.json").read_bytes())["holdout"]:
            raise ValueError("Corrected Q21 used a different panel")
        reference = baseline["run_id"]
        evidence["parent_prompt"] = prior["prompts"]["original"]
        evidence["comparison_prompt"] = baseline["prompt"]
        if change == "q21-check":
            second_path, = cfg.glob(stem + "two-way/run.json")
            second = json.loads(second_path.read_bytes())
            second_ids = json.loads((second_path.parent / "questions.json").read_bytes())["holdout"]
            if (second["stage"] != "complete" or second["source_hashes"] != hashes
                    or second["prompt"] != TWO_WAY_PROMPT or second_ids != reference_ids
                    or second["comparison"] != reference):
                raise ValueError("Expected the matched previous two-way replay")
            evidence["two_way_comparison"] = second["run_id"]
    elif change == "free-q21":
        sampling_path, = cfg.glob(stem + "relaxed-q21/run.json")
        sampled = json.loads(sampling_path.read_bytes())
        if sampled["stage"] != "complete" or sampled["prompt"] != prompt or hashes != sampled["source_hashes"]:
            raise ValueError("Expected completed, prompt-matched sampling")
        evidence["training_draws"] = sampled["run_id"]
    else:
        evidence["parent_prompt"] = prior["prompts"]["original"]
        evidence["required_exact"] = {"multiply_subtract": 31, "other_five": 250}
    rows = split_rows(kit, "holdout")
    ids = [row["id"] for row in rows]
    if len(ids) != 300 or ids != json.loads((prior_path.parent / "questions.json").read_bytes())["holdout"]:
        raise ValueError("Development question order differs from the free-prompts comparison")
    dst = allocate_run(cfg, "D_grpo-reward-sampling", "Q24", "T67", description=change, notebook_feature=FEATURE)
    write_json(dst / "questions.json", {"holdout": ids})
    state = dict(run_id=dst.name, change=change, parent=PARENT, source=SOURCE, source_hashes=hashes,
                 gpu=torch.cuda.get_device_name(), base_revision=BASE_REVISION, prompt=prompt,
                 decoding="unrestricted greedy", max_new_tokens=128, do_sample=False, num_beams=1,
                 num_return_sequences=1, comparison=reference, **evidence)
    def report(stage, **fields):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(dst / "run.json", state)
        print(dst.name, stage, flush=True)
    try:
        report("greedy holdout")
        group_model.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                                               allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        path = root / "evaluations/holdout" / dst.name / "predictions.csv"
        args = SimpleNamespace(kit=kit, dtype="bf16", adapter=source, max_new_tokens=128, split="holdout",
                               prompt=variant, output=path)
        group_model.predict(args, rows=rows, render_prompt=experiment_prompt)
        metrics = holdout_scores(rows, read_records(path.with_suffix(".jsonl")))
        if adapter_hashes(source) != hashes:
            raise RuntimeError("Frozen source changed")
        if change == "product-line":
            hard = metrics["DD * DD - DD"]["exact"]
            other = sum(v["exact"] for v in metrics.values()) - hard
            state["greedy_gate_passed"] = hard >= 31 and other == 250
        report("complete", metrics=metrics)
    except Exception as error:
        report("failed", error=repr(error))
        raise


def run(kit, change=""):
    if change in ("free-q21", "product-line", "two-way", "q21-check"):
        return greedy_prompt_replay(kit, change)
    import baseline, gc, group_model, torch
    from types import SimpleNamespace
    from group_model import load_model, completion_length
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import GenerationConfig, LogitsProcessorList, set_seed
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Select the project L4")
    root = drive_results()
    config = root/"configs"
    source = root/"checkpoints"/PARENT/SOURCE
    hashes = adapter_hashes(source)
    ref = json.loads((config/Q21/"run.json").read_bytes())
    if ref["stage"] != "complete" or ref["source_hashes"] != hashes or hashes["adapter_model.safetensors"] != WEIGHT:
        raise ValueError("Unexpected checkpoint")
    excluded = json.loads((config/T66/"questions.json").read_bytes())["excluded"]
    rows = eligible_questions(read_rows(kit/"train.csv"),excluded)
    labels = {r["expression"]:int(r["answer"]) for r in rows}
    questions = list(labels)
    ids = [r["id"] for r in rows]
    if len(labels) != 248 or sum(map(subset,questions)) != 205 or ids != json.loads((config/Q21/"questions.json").read_bytes())["train"]:
        raise ValueError("Unexpected training panel")
    if set(labels) & {r["expression"] for split in ("holdout","validation") for r in split_rows(kit,split)}:
        raise ValueError("Training and evaluation overlap")
    suffix = "-"+change if change else ""
    free = change == "free-prompts"
    arms = FREE_PROMPTS if free else ARMS
    if change == "relaxed-q21":
        arms = ("unrestricted", *ARMS)
    prompts_by_arm = {arm: free_messages("{expression}", arm)[0]["content"] for arm in arms} if free else {}
    prompt = None if free else experiment_prompt("{expression}",change)[0]["content"]
    if any(config.glob("*_D_grpo-reward-sampling-Q24-fromT67-first-suffix"+suffix+"/run.json")):
        raise FileExistsError("Inspect existing Q24 first")
    dst = allocate_run(config,"D_grpo-reward-sampling","Q24","T67",description=change,notebook_feature=FEATURE)
    out = root/"evaluations/train"/dst.name
    out.mkdir(parents=True,exist_ok=False)
    question_info = dict(train=ids, excluded=sorted(excluded))
    if free:
        held = split_rows(kit, "holdout")
        question_info["holdout"] = [r["id"] for r in held]
    write_json(dst/"questions.json", question_info)
    state = dict(run_id=dst.name,parent=PARENT,source=SOURCE,source_hashes=hashes,reference=Q21,
                 gpu=torch.cuda.get_device_name(),base_revision=BASE_REVISION,seed=SEED,
                 temperature=1.0,top_p=1.0,top_k=None,draws=DRAW_COUNT,max_new_tokens=128,
                 change=change,prompt=prompt,threshold=THRESHOLD)
    if free:
        state.update(prompts=prompts_by_arm, decoding="unrestricted", holdout={})
    def report(stage,**data):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**data)
        write_json(dst/"run.json",state)
        print(dst.name,stage,data.get("arm",""),data.get("completed_expressions",""),flush=True)
    try:
        report("loading")
        baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,
                                          allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        base,tok = load_model()
        tok.padding_side = "left"
        model = PeftModel.from_pretrained(base,str(source),is_trainable=False).eval()
        model.requires_grad_(False)
        ends = model.generation_config.eos_token_id
        eos = set(ends if isinstance(ends,list) else [ends])
        gen = GenerationConfig(max_new_tokens=128,do_sample=True,num_return_sequences=DRAW_COUNT,
                               temperature=1.0,top_p=1.0,top_k=None,repetition_penalty=1.0,
                               eos_token_id=ends,pad_token_id=tok.pad_token_id)
        panels, metrics = {}, {}
        if change == "relaxed-q21":
            chats = [experiment_prompt(q, change) for q in questions]
            lengths = [len(tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)) for chat in chats]
            state["prompt_tokens"] = {"min": min(lengths), "max": max(lengths),
                                     "context_window": int(base.config.max_position_embeddings)}
            state["decoding_arms"] = list(arms)
        for arm in arms:
            render = (lambda expr: free_messages(expr, arm)) if free else (lambda expr: experiment_prompt(expr, change))
            processor = None if free or arm == "unrestricted" else FirstProduct(tok, arm=="trailing-zero")
            set_seed(SEED)
            records = panels[arm] = []
            with (out/(arm+".jsonl")).open("x") as stream:
                for start in range(0,len(questions),8):
                    batch = questions[start:start+8]
                    prompts = [tok.apply_chat_template(render(q),tokenize=False,add_generation_prompt=True) for q in batch]
                    inputs = tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
                    width = inputs["input_ids"].shape[1]
                    with torch.inference_mode():
                        generated = model.generate(**inputs,generation_config=gen,use_cache=True,
                            logits_processor=None if processor is None else LogitsProcessorList([processor.processor(width)]))[:,width:]
                    texts = tok.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    for i,(text,tokens) in enumerate(zip(texts,generated.tolist(),strict=True)):
                        size,finished = completion_length(tokens,eos)
                        row = dict(expression=batch[i//DRAW_COUNT],draw=i%DRAW_COUNT,completion=text,tokens=size,finished=finished)
                        records.append(row)
                        stream.write(json.dumps(row)+"\n")
                    stream.flush()
                    if start%32 == 0: report("sampling",arm=arm,completed_expressions=start+len(batch))
            if free:
                metrics[arm], eligible = summarize(records, labels, False)
            else:
                metrics[arm], eligible = score(arm,records,labels)
            report("arm complete",arm=arm,completed_expressions=len(questions),metrics=metrics)
        pairs = control_pairs(root,labels,eligible,panels,change)
        write_json(out/"pairs.json",pairs)
        coverage = len(pairs) >= THRESHOLD
        if free:
            del model, base
            gc.collect()
            torch.cuda.empty_cache()
            group_model.MODEL = baseline.MODEL
            for arm in arms:
                report("greedy holdout",arm=arm)
                path = root/"evaluations/holdout"/dst.name/arm/"predictions.csv"
                args = SimpleNamespace(kit=kit, dtype="bf16", adapter=source, max_new_tokens=128,
                                       split="holdout", prompt=arm, output=path)
                group_model.predict(args, rows=held, render_prompt=free_messages)
                state["holdout"][arm] = holdout_scores(held, read_records(path.with_suffix(".jsonl")))
            other = {arm: sum(v["exact"] for t,v in state["holdout"][arm].items() if t != "DD * DD - DD")
                     for arm in arms}
            state.update(other_five_exact=other, paired_coverage_passed=coverage)
            coverage = coverage and other["conditional"] >= other["original"]
        if hashes != adapter_hashes(source):
            raise RuntimeError("Frozen checkpoint changed")
        report("complete",metrics=metrics,finished_joint=len(eligible),matched=len(pairs),gate_passed=coverage)
    except Exception as exc:
        report("failed",error=repr(exc))
        raise

if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "")
