"""T64 paired SFT warm-ups and a frozen multiply–subtract sampling comparison."""
import gc
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
from math import ceil
from pathlib import Path

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from chained_equations import NORMALIZE, masked_chain_example, relaxed_trace
from fresh_hierarchy import CAP, G, draws, messages, working_tier
from group_recipes import allocate_run, recipe, template_of, training_pool
from group_workflow import drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer

SOURCE = "12-05-22-08_C_sft-grpo-T61-fromT58-fresh-hierarchy"
DIGEST = "a86d8fd653d2fd972ad92607fceee98acacfee48039ce5b4e8aa673843e431b3"
HARD = "DD * DD - DD"
ARMS = ("final-only", "final-plus-structure")
EVAL_SEED = 6442
ONE_LINE = "one-line"
NATURAL = "natural-lines"
DIGITS = "digit-weight"
NEWLINE = "final-newline"
LENGTH = "length-band"
LENGTH_MIN, LENGTH_MAX = 8, 32
STRONG = "length-04"
WIDE = "wide-newline"
EOS_DOUBLE = "eos-double"
WIDE_BAND = "wide-band"
PLACEMENT = "final-placement"
LATE_DOUBLE = "late-double"
EQUATION_GATE = "equation-gate"
SOFT_GATE = "soft-gate"
BEFORE_EQUATION_WEIGHT = 0.05
PLACEMENT_ARMS = (PLACEMENT, LATE_DOUBLE, EQUATION_GATE, SOFT_GATE)
PLACEMENT_RUN = "12-06-02-32_C_sft-grpo-T64-fromT63-matched-warmup-final-placement"
PLACEMENT_WEIGHT = 0.1
WIDE_BAND_RUN = "12-06-02-15_C_sft-grpo-T64-fromT63-matched-warmup-wide-band"
WIDE_ARMS = (WIDE, EOS_DOUBLE, WIDE_BAND, *PLACEMENT_ARMS)
WIDE_RUN = "12-06-01-25_C_sft-grpo-T64-fromT63-matched-warmup-wide-newline"
WIDE_MAX = 72
WIDE_NEWLINE_WEIGHT = 0.2
LENGTH_WEIGHTS = {LENGTH: 0.1, STRONG: 0.4, WIDE: 0.4, EOS_DOUBLE: 0.4, WIDE_BAND: 0.1}
STRONG_RUN = "12-06-01-09_C_sft-grpo-T64-fromT63-matched-warmup-length-04"
LENGTH_RUN = "12-06-00-37_C_sft-grpo-T64-fromT63-matched-warmup-length-band"
NEWLINE_RUN = "12-06-00-25_C_sft-grpo-T64-fromT63-matched-warmup-final-newline"
NEWLINE_COEFFICIENT = 0.1
ONE_LINE_RUN = "12-05-23-43_C_sft-grpo-T64-fromT63-matched-warmup-one-line"
PAIRED_RUN = "12-05-23-17_C_sft-grpo-T64-fromT63-matched-warmup"


def equation_text(text):
    lines = text.strip().splitlines()
    if not lines or parse_answer(text) == INVALID:
        return ""
    final = lines[-1]
    equations = [line for line in lines[:-1] if relaxed_trace(line + "\n" + final)]
    return "\n".join([*equations, final]) if equations else ""


def working_lines(text):
    return [line for line in text.strip().splitlines()[:-1] if any(c.isalnum() for c in line)]


def has_equals(line):
    return "=" in line or "＝" in line


def demonstrations(rows, source, one_line=False, natural_lines=False):
    if sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected T63 base draw archive")
    by_id = {row["id"]: row for row in rows}
    selected = {}
    seen = defaultdict(set)
    with source.open() as stream:
        for line in stream:
            item = json.loads(line)
            key, draw = item["id"], item["draw"]
            row = by_id[key]
            if draw not in range(G) or draw in seen[key]:
                raise ValueError("Duplicate or invalid source draw")
            seen[key].add(draw)
            if not item["finished"] or parse_answer(item["text"]) != int(row["answer"]):
                continue
            if one_line or natural_lines:
                lines = working_lines(item["text"])
                if lines:
                    line = next((line for line in reversed(lines) if has_equals(line)), lines[-1])
                    if key not in selected or (has_equals(line) and not selected[key]["has_equals"]):
                        selected[key] = dict(draw=draw, line=line, has_equals=has_equals(line))
                        if natural_lines:
                            selected[key]["working"] = "\n".join(item["text"].strip().splitlines()[:-1])
                continue
            text = equation_text(item["text"])
            if text:
                linked = working_tier(row["expression"], text) >= 0.3
                if key not in selected or (linked and not selected[key]["linked"]):
                    selected[key] = dict(draw=draw, text=text, linked=linked)
    if seen.keys() != by_id.keys() or any(len(indices) != G for indices in seen.values()):
        raise ValueError("Incomplete or unexpected source question IDs")
    return selected


def one_line_example(tok, row, demonstration, double_answer_digits=False, penalize_final_newline=False, length_band=False):
    prefix = tok.apply_chat_template(messages(row["expression"]), tokenize=True, add_generation_prompt=True)
    gold = str(row["answer"])
    final = "FINAL: " + gold
    working = demonstration.get("working", demonstration["line"]) + "\n" if demonstration is not None else ""
    text = working + final
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    # With no observed work, condition on the marker and train just the supplied answer and EOS.
    start = len(working) if working else len("FINAL: ")
    labels = []
    for token, (lo, hi) in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
        segment = text[lo:hi]
        layout = (working and lo < start and ("\n" in segment or has_equals(segment))
                  and not any(c.isalnum() for c in text[lo:min(hi, start)]))
        answer_token = not working and lo < start < hi and text[lo:start].isspace()
        supervised = lo >= start or layout or answer_token
        if supervised and working and lo < start and any(c.isnumeric() for c in text[lo:min(hi, start)]):
            raise ValueError("An intermediate numeric token escaped the SFT mask")
        labels.append(token if supervised else -100)
    sequence = dict(input_ids=prefix + encoded["input_ids"] + [tok.eos_token_id],
                    labels=[-100] * len(prefix) + labels + [tok.eos_token_id])
    if length_band:
        # Logits after the final prompt token predict a stop with zero response tokens.
        sequence["response_span"] = (len(prefix) - 1, min(len(encoded["input_ids"]), CAP - 1))
    if penalize_final_newline:
        # A logit at i-1 predicts token i. Record the remaining literal marker at each boundary.
        marker_start = len(working)
        marker_end = marker_start + len("FINAL:")
        answer_start = len(text) - len(gold)
        sequence["newline_sites"] = [
            (len(prefix) + i - 1, text[lo:marker_end])
            for i, (lo, hi) in enumerate(encoded["offset_mapping"])
            if marker_start <= lo <= answer_start and hi > lo
        ]
        if not any(suffix == "" for _, suffix in sequence["newline_sites"]):
            raise ValueError("Tokenizer has no prediction site between FINAL: and the answer")
    if double_answer_digits and template_of(row["expression"]) == HARD:
        digits = gold.lstrip("+-")
        first_digit = len(text) - len(digits)
        positions = []
        pieces = []
        for i, (lo, hi) in enumerate(encoded["offset_mapping"]):
            if hi > first_digit and lo < hi:
                piece = text[lo:hi]
                if not piece.isascii() or not piece.isdigit() or labels[i] == -100:
                    raise ValueError("Final digit token is masked or crosses a non-digit boundary")
                positions.append(len(prefix) + i)
                pieces.append(piece)
        if not positions or "".join(pieces) != digits:
            raise ValueError("Incomplete final digit token coverage")
        sequence["double_positions"] = positions
    return {"final": sequence}


def training_example(tok, row, demonstration=None):
    from group_model import sft_example
    expr = row["expression"]
    final = sft_example(tok, messages(expr), "FINAL: " + str(row["answer"]))
    if demonstration is None:
        return {"final": final}
    text = demonstration["text"]
    work = masked_chain_example(tok, expr, text)
    # Keep only model-written working syntax. The final target is scored once, in its own sequence.
    prefix = tok.apply_chat_template(messages(expr), tokenize=True, add_generation_prompt=True)
    work_end = text.rfind("\n") + 1
    spans = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for i, (_, end) in enumerate(spans, len(prefix)):
        if end > work_end:
            work["labels"][i] = -100
    work["labels"][-1] = -100
    return dict(final=final, working=work, weight=0.5 if demonstration["linked"] else 0.25)


def collate(rows, pad_id, late_multiplier=1.0):
    from group_model import sft_batch
    import torch
    extras = [row for row in rows if "working" in row]
    sequences = [row["final"] for row in rows] + [row["working"] for row in extras]
    batch = sft_batch(sequences, pad_id)
    if any("double_positions" in seq for seq in sequences):
        weights = batch["labels"].ne(-100).float()
        for i, seq in enumerate(sequences):
            if "double_positions" in seq:
                weights[i, seq["double_positions"]] = 2.0
        batch["token_weights"] = weights
    if "newline_sites" in sequences[0]:
        sites = defaultdict(list)
        for row, seq in enumerate(sequences):
            for position, suffix in seq["newline_sites"]:
                sites[suffix].append((row, position))
        batch["newline_sites"] = {suffix: torch.tensor(indices) for suffix, indices in sites.items()}
    if "response_span" in sequences[0]:
        batch["response_spans"] = torch.tensor([seq["response_span"] for seq in sequences])
    batch["weight"] = torch.tensor([1.0] * len(rows) + [row["weight"] for row in extras])
    if "placement" in rows[0]:
        batch["placement"] = collate_placement([row["placement"] for row in rows], pad_id, late_multiplier)
    batch["question_count"] = len(rows)
    return batch


def loss_coefficients(batch, mask, double_final_eos=False):
    weights = batch["token_weights"][:, 1:] if "token_weights" in batch else mask
    row_scale = batch["weight"] / weights.sum(dim=1)
    coefficients = weights * row_scale[:, None]
    if double_final_eos:
        # The final unpadded target is EOS. Labels and logits have already been shifted.
        last = batch["attention_mask"].sum(dim=1, keepdim=True) - 2
        coefficients.scatter_(1, last, 2 * coefficients.gather(1, last))
    return coefficients[mask]


def newline_candidates(tok, suffixes):
    # Include tokens such as ":\n" that emit the marker ending and the illegal break together.
    alternatives = "|".join(re.escape(s) for s in sorted(suffixes, key=len, reverse=True))
    starts_with_break = re.compile(r"^(" + alternatives + r")[ \t]*[\r\n]")
    by_suffix = defaultdict(list)
    ids = sorted(set(tok.get_vocab().values()) - set(tok.all_special_ids))
    for start in range(0, len(ids), 4096):
        chunk = ids[start:start + 4096]
        pieces = tok.batch_decode([[i] for i in chunk], clean_up_tokenization_spaces=False)
        for token_id, piece in zip(chunk, pieces, strict=True):
            match = starts_with_break.match(piece)
            if match:
                by_suffix[match[1]].append(token_id)
    if not by_suffix[""]:
        raise ValueError("Tokenizer newline candidates are missing")
    return dict(by_suffix)


def boundary_unlikelihood(logits, sites, candidates, question_count):
    import torch
    total = logits.new_zeros((), dtype=torch.float32)
    for suffix, indices in sites.items():
        if suffix in candidates:
            site_logits = logits[indices[:, 0], indices[:, 1]].float()
            bad_logits = site_logits.index_select(-1, candidates[suffix])
            log_mass = bad_logits.logsumexp(-1) - site_logits.logsumexp(-1)
            bad_mass = log_mass.exp().clamp(max=1 - torch.finfo(torch.float32).eps)
            total = total - torch.log1p(-bad_mass).sum()
    return total / question_count


def length_cost(length, maximum=LENGTH_MAX):
    return (LENGTH_MIN - length).clamp_min(0) + (length - maximum).clamp_min(0)


def length_band_loss(logits, spans, eos_id, maximum=LENGTH_MAX):
    """Expected distance from the band along each available teacher-forced prefix.

    Treat survival beyond the final observed prefix as a stop one token later.
    The original sampling cap bounds that last length. No padding or prompt tokens
    are interpreted as response tokens.
    """
    import torch
    start, last = spans.unbind(1)
    lengths = torch.arange(int(last.max()) + 1, device=logits.device)
    valid = lengths[None, :] <= last[:, None]
    row, t = valid.nonzero(as_tuple=True)
    available = logits[row, start[row] + t].float()
    eos = (available[:, eos_id] - available.logsumexp(-1)).exp()
    hazard = eos.new_zeros(valid.shape).index_put((row, t), eos)
    surviving = (1 - hazard).cumprod(dim=1)
    before = torch.cat([torch.ones_like(surviving[:, :1]), surviving[:, :-1]], dim=1)
    observed_cost = (before * hazard * length_cost(lengths, maximum)).sum(dim=1)
    terminal_cost = surviving[:, -1] * length_cost(last + 1, maximum)
    return (observed_cost + terminal_cost).mean()


def placement_sites(tok, prompt, work, marker, require_equation=False, soft_gate=False):
    """Use only observed line boundaries from the selected training draw."""
    early = [([], "start")]
    late = []
    prefix = ""
    steps = 0
    for line in work.splitlines():
        prefix += line + "\n"
        if relaxed_trace(line + "\nFINAL: 0"):
            steps += line.translate(NORMALIZE).count("=")
        ids = tok.encode(prefix, add_special_tokens=False)
        if tok.encode(prefix + "FINAL:", add_special_tokens=False) != ids + marker:
            raise ValueError("FINAL: tokenization crosses the line boundary")
        if len(ids) + len(marker) > CAP:
            break
        if steps >= 4 or len(ids) >= WIDE_MAX:
            if (require_equation or soft_gate) and steps == 0:
                if soft_gate and not late:
                    late.append((ids, "budget-before-equation"))
                # Keep scanning original lines without introducing extra early sites.
                continue
            late.append((ids, "budget"))
            break
        if steps == 0 and prefix.strip():
            # Use at most one extra early site per question, so prose is not overweighted.
            early[1:] = [(ids, "before-equation")]
    return [(prompt + ids + marker[:-1], kind) for ids, kind in early + late]


def collate_placement(groups, pad_id, late_multiplier=1.0):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    sequences, late, weights = [], [], []
    late_weights = {"budget": late_multiplier, "budget-before-equation": BEFORE_EQUATION_WEIGHT / PLACEMENT_WEIGHT}
    for sites in groups:
        early_count = sum(kind not in late_weights for _, kind in sites)
        for ids, kind in sites:
            sequences.append(torch.tensor(ids))
            late.append(kind in late_weights)
            weights.append(late_weights[kind] if kind in late_weights else 1.0 / early_count)
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(s) for s in sequences])
    return dict(input_ids=ids, attention_mask=torch.arange(ids.size(1))[None, :] < lengths[:, None],
                lengths=lengths, late=torch.tensor(late), weights=torch.tensor(weights))


def placement_loss(logits, batch, marker, question_count):
    """Binary log loss for the full canonical marker, using causal token probabilities."""
    import torch
    lengths = batch["lengths"]
    positions = lengths[:, None] - len(marker) + torch.arange(len(marker), device=logits.device)
    at_marker = logits[torch.arange(len(lengths), device=logits.device)[:, None], positions].float()
    target = marker[None, :, None].expand(len(lengths), -1, -1)
    log_p = (at_marker.gather(2, target).squeeze(2) - at_marker.logsumexp(dim=2)).sum(dim=1)
    # -expm1(log_p) is stable near probability one.
    early_loss = -(-log_p.expm1()).clamp_min(torch.finfo(log_p.dtype).tiny).log()
    return (torch.where(batch["late"], -log_p, early_loss) * batch["weights"]).sum() / question_count


def trainer_class(newline_ids=None, length_eos_id=None, length_weight=0.1, *,
                  maximum=LENGTH_MAX, newline_weight=NEWLINE_COEFFICIENT, double_final_eos=False, marker=None):
    from transformers import Trainer
    from torch.nn.functional import cross_entropy

    class WarmupTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"][:, 1:]
            outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            mask = labels.ne(-100)
            selected = outputs.logits[:, :-1][mask].float()
            token_losses = cross_entropy(selected, labels[mask], reduction="none")
            loss = (token_losses * loss_coefficients(inputs, mask, double_final_eos)).sum() / inputs["question_count"]
            if newline_ids is not None:
                loss = loss + newline_weight * boundary_unlikelihood(
                    outputs.logits, inputs["newline_sites"], newline_ids, inputs["question_count"])
            if length_eos_id is not None:
                loss = loss + length_weight * length_band_loss(
                    outputs.logits, inputs["response_spans"], length_eos_id, maximum)
            if marker is not None:
                import torch
                sites = inputs["placement"]
                # Preserve the ordinary SFT dropout RNG progression across updates.
                with torch.random.fork_rng(devices=[outputs.logits.device]):
                    probe = model(input_ids=sites["input_ids"], attention_mask=sites["attention_mask"])
                loss = loss + PLACEMENT_WEIGHT * placement_loss(probe.logits, sites, marker, inputs["question_count"])
            return (loss, outputs) if return_outputs else loss

    return WarmupTrainer


def fit(arm, rows, selected, destination, expect_hash, placement_work=None):
    from functools import partial
    from group_model import build_adapter, load_model, save_adapter
    from transformers import TrainingArguments, set_seed
    set_seed(SEED)
    base, tok = load_model()
    model, count = build_adapter(base, recipe("T35"), None)
    model.config.use_cache = False
    initial = sha256()
    for name, param in sorted(model.named_parameters()):
        if param.requires_grad:
            initial.update(name.encode())
            initial.update(param.detach().cpu().numpy().tobytes())
    digest = initial.hexdigest()
    if count != 549888 or (expect_hash and digest != expect_hash):
        raise ValueError("Initial LoRA differs between warm-ups")
    variant_audit = {}
    newline_ids = None
    marker = None
    maximum = WIDE_MAX if arm in WIDE_ARMS else LENGTH_MAX
    newline_weight = WIDE_NEWLINE_WEIGHT if arm in (WIDE, EOS_DOUBLE) else NEWLINE_COEFFICIENT
    length_weight = LENGTH_WEIGHTS.get(arm)
    with_length = length_weight is not None
    late_multiplier = 2.0 if arm == LATE_DOUBLE else 1.0
    with_newline = arm in (NEWLINE, *PLACEMENT_ARMS) or with_length
    if arm in (ONE_LINE, NATURAL, DIGITS) or with_newline:
        examples = [one_line_example(tok, row, selected.get(row["id"]),
                                     double_answer_digits=arm == DIGITS, penalize_final_newline=with_newline,
                                     length_band=with_length)
                    for row in rows]
        if arm in PLACEMENT_ARMS:
            import torch
            marker_ids = tok.encode("FINAL:", add_special_tokens=False)
            if tok.decode(marker_ids) != "FINAL:" or not placement_work:
                raise ValueError("Missing marker tokens or saved training prefixes")
            marker = torch.tensor(marker_ids, device=model.device)
            kinds = Counter()
            for ex, row in zip(examples, rows, strict=True):
                prompt = tok.apply_chat_template(messages(row["expression"]), tokenize=True, add_generation_prompt=True)
                ex["placement"] = placement_sites(tok, prompt, placement_work.get(row["id"], ""),
                                                  marker_ids, require_equation=arm == EQUATION_GATE, soft_gate=arm == SOFT_GATE)
                kinds.update(kind for _, kind in ex["placement"])
            if kinds["start"] != len(rows) or not kinds["budget"]:
                raise ValueError("Early or late placement sites missing")
            variant_audit["final_placement"] = dict(coefficient=PLACEMENT_WEIGHT, marker_ids=marker_ids,
                sites_per_epoch=dict(kinds), max_steps=4, max_work_tokens=WIDE_MAX, source_draws=len(placement_work))
            if arm == SOFT_GATE:
                variant_audit["final_placement"].update(early_coefficient=PLACEMENT_WEIGHT,
                    before_equation_coefficient=BEFORE_EQUATION_WEIGHT, after_equation_coefficient=PLACEMENT_WEIGHT)
            if arm == EQUATION_GATE:
                variant_audit["final_placement"].update(early_coefficient=PLACEMENT_WEIGHT,
                    late_coefficient=PLACEMENT_WEIGHT, late_requires_equation=True)
            if arm == LATE_DOUBLE:
                variant_audit["final_placement"].update(early_coefficient=PLACEMENT_WEIGHT,
                    late_coefficient=PLACEMENT_WEIGHT * late_multiplier, late_multiplier=late_multiplier)
        if with_newline:
            import torch
            site_counts = Counter(suffix for ex in examples for _, suffix in ex["final"]["newline_sites"])
            candidates = newline_candidates(tok, site_counts)
            newline_ids = {s: torch.tensor(ids, device=model.device) for s, ids in candidates.items()}
            variant_audit["newline_penalty"] = dict(
                coefficient=newline_weight, question_count=len(examples),
                sites_per_epoch={s: site_counts[s] for s in candidates},
                candidate_tokens={s: len(ids) for s, ids in candidates.items()},
                normalize="sum over boundary sites, mean over questions")
        if with_length:
            ends = [ex["final"]["response_span"][1] + 1 for ex in examples]
            variant_audit["length_loss"] = dict(
                coefficient=length_weight, minimum=LENGTH_MIN, maximum=maximum,
                cap=CAP, eos_token_id=tok.eos_token_id, questions=len(ends),
                below_band_horizon=sum(n < LENGTH_MIN for n in ends),
                above_band_horizon=sum(n > maximum for n in ends), longest_horizon=max(ends),
                estimator="expected token distance, censored one token after last teacher-forced prefix")
            if arm not in WIDE_ARMS and max(ends) <= maximum:
                raise ValueError("The available SFT prefixes do not cover the long-output tail")
        if arm == EOS_DOUBLE:
            for ex, row in zip(examples, rows, strict=True):
                seq = ex["final"]
                if (seq["labels"][-1] != tok.eos_token_id or seq["input_ids"][-1] != tok.eos_token_id
                        or seq["labels"][-2] != seq["input_ids"][-2]
                        or not tok.decode([seq["labels"][-2]]).endswith(str(row["answer"])[-1])):
                    raise ValueError("Expected the complete final integer immediately before supervised EOS")
            variant_audit["terminal_eos"] = dict(multiplier=2, sites_per_epoch=len(examples),
                eos_token_id=tok.eos_token_id, denominator="control supervised-token count per question")
        if arm == DIGITS:
            weighted = [len(ex["final"]["double_positions"]) for ex in examples if "double_positions" in ex["final"]]
            variant_audit = dict(weighted_questions=len(weighted), weighted_digit_tokens_per_epoch=sum(weighted),
                               final_digit_weight=2, normalize="per-question sum of supervised token weights")
            if len(weighted) != sum(template_of(row["expression"]) == HARD for row in rows):
                raise ValueError("Unexpected multiply–subtract weighting coverage")
    else:
        examples = [training_example(tok, row, selected.get(row["id"]) if arm == ARMS[1] else None)
                    for row in rows]
    args = TrainingArguments(**dict(common_args(), output_dir="/content/t64-" + arm),
                             num_train_epochs=2, per_device_train_batch_size=8,
                             gradient_accumulation_steps=1, learning_rate=1.5e-5, optim="adamw_torch",
                             group_by_length=False, remove_unused_columns=False, disable_tqdm=True)
    trainer_type = trainer_class(newline_ids, tok.eos_token_id if with_length else None, length_weight,
                                 maximum=maximum, newline_weight=newline_weight, double_final_eos=arm == EOS_DOUBLE, marker=marker)
    trainer = trainer_type(model=model, args=args, train_dataset=examples,
                           data_collator=partial(collate, pad_id=tok.pad_token_id, late_multiplier=late_multiplier))
    result = trainer.train()
    if trainer.state.global_step != 2 * ceil(len(rows) / 8):
        raise ValueError("Unexpected SFT update count")
    save_adapter(model, tok, destination)
    return dict(initial_sha256=digest, parameters=count, updates=trainer.state.global_step,
                seconds=result.metrics["train_runtime"], hashes=adapter_hashes(destination), **variant_audit)


def count_draws(row, text):
    final = parse_answer(text)
    correct = final == int(row["answer"])
    tier = working_tier(row["expression"], text)
    linked = tier >= 0.3
    stripped = equation_text(text)
    recognized = bool(stripped and working_tier(row["expression"], stripped) >= 0.3)
    return dict(parsed=final != INVALID, correct=correct, linked=linked, linked_correct=linked and correct,
                linked_products=tier == 0.4, linked_with_prose=recognized,
                linked_correct_with_prose=recognized and correct)


def summarize(records):
    if not records:
        raise ValueError("Missing probe draws")
    names = records[0]["metrics"].keys()
    by_id = defaultdict(list)
    for row in records:
        by_id[row["id"]].append(row)
    if len(by_id) != 50 or any(sorted(row["draw"] for row in group) != list(range(G))
                               for group in by_id.values()):
        raise ValueError("Incomplete comparison probe")
    return dict(draws=len(records), questions=len(by_id),
                per_draw={key: sum(row["metrics"][key] for row in records) for key in names},
                any_of_eight={key: sum(any(row["metrics"][key] for row in group) for group in by_id.values())
                              for key in names})


def format_summary(records, tokenizer, report_band=False, maximum=LENGTH_MAX):
    import statistics
    counts = Counter()
    lengths = []
    for item in records:
        text = item["text"]
        lengths.append(len(tokenizer.encode(text, add_special_tokens=False)))
        valid = parse_answer(text) != INVALID
        lines = working_lines(text) if valid else []
        eq = any(has_equals(line) for line in lines)
        counts.update(work_and_final=bool(lines), equals_and_final=eq,
                      work_and_correct=bool(lines) and item["metrics"]["correct"],
                      equals_and_correct=eq and item["metrics"]["correct"],
                      completed=bool(item["finished"]))
    if report_band:
        counts.update(below_band=sum(n < LENGTH_MIN for n in lengths),
                      within_band=sum(LENGTH_MIN <= n <= maximum for n in lengths),
                      above_band=sum(n > maximum for n in lengths),
                      max_text_tokens=max(lengths))
    lengths.sort()
    return dict(counts, median_text_tokens=statistics.median(lengths),
                p90_text_tokens=lengths[ceil(0.9 * len(lengths))-1])


def run(kit, one_line=False, natural_lines=False, digit_weight=False, final_newline=False,
        length_band=False, length_04=False, wide_newline=False, eos_double=False, wide_band=False, final_placement=False, late_double=False, equation_gate=False, soft_gate=False):
    import baseline
    import torch
    from huggingface_hub import snapshot_download
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("Select the existing single NVIDIA L4")
    baseline.MODEL = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=BASE_REVISION,
                                       allow_patterns=["*.safetensors", "*.json", "merges.txt"])
    root = drive_results()
    rows = read_rows(kit / "train.csv")
    train_ids = set(training_pool(rows, "standard"))
    rows = [row for row in rows if row["id"] in train_ids]
    hold = [row for row in split_rows(kit, "holdout") if template_of(row["expression"]) == HARD]
    if len(rows) != 1500 or len(hold) != 50 or any(row["id"] in train_ids for row in hold):
        raise ValueError("Unexpected train/probe split")
    variant = NATURAL if natural_lines else ONE_LINE if one_line else None
    if digit_weight:
        variant = DIGITS
    if final_newline:
        variant = NEWLINE
    control_run, control_arms = (ONE_LINE_RUN, (ONE_LINE,)) if variant in (NATURAL, DIGITS, NEWLINE) else (PAIRED_RUN, ARMS)
    if soft_gate:
        variant, control_run, control_arms = SOFT_GATE, PLACEMENT_RUN, (PLACEMENT,)
    elif equation_gate:
        variant, control_run, control_arms = EQUATION_GATE, PLACEMENT_RUN, (PLACEMENT,)
    elif late_double:
        variant, control_run, control_arms = LATE_DOUBLE, PLACEMENT_RUN, (PLACEMENT,)
    elif final_placement:
        variant, control_run, control_arms = PLACEMENT, WIDE_BAND_RUN, (WIDE_BAND,)
    elif wide_band:
        variant, control_run, control_arms = WIDE_BAND, LENGTH_RUN, (LENGTH,)
    elif eos_double:
        variant, control_run, control_arms = EOS_DOUBLE, WIDE_RUN, (WIDE,)
    elif wide_newline:
        variant, control_run, control_arms = WIDE, STRONG_RUN, (STRONG,)
    elif length_04:
        variant, control_run, control_arms = STRONG, LENGTH_RUN, (LENGTH,)
    elif length_band:
        variant, control_run, control_arms = LENGTH, NEWLINE_RUN, (NEWLINE,)
    with_placement = variant in PLACEMENT_ARMS
    with_length = variant in LENGTH_WEIGHTS
    report_max = WIDE_MAX if variant in WIDE_ARMS else LENGTH_MAX
    selected = demonstrations(rows, root / "logs" / SOURCE / "base-draws.jsonl",
                              one_line or digit_weight or final_newline or with_length or with_placement,
                              natural_lines or with_placement)
    placement_work = {key: ex.pop("working") for key, ex in selected.items()} if with_placement else None
    reference_hash = None
    if variant:
        parent = root / "configs" / control_run
        reference = json.loads((parent / "run.json").read_text())
        questions = json.loads((parent / "questions.json").read_text())
        if (reference["stage"] != "complete" or reference["probe_seed"] != EVAL_SEED
                or reference["base_revision"] != BASE_REVISION or reference["train_seed"] != SEED
                or questions != dict(training=[r["id"] for r in rows], probe=[r["id"] for r in hold])):
            raise ValueError("Mismatched T64 reference run or question order")
        reference_hash = reference["fit"][control_arms[0]]["initial_sha256"]
        if variant in (NATURAL, DIGITS, NEWLINE, *PLACEMENT_ARMS) or with_length:
            saved_selection = json.loads((parent / "structure.json").read_text())
            identities = {key: {k: v for k, v in demo.items() if k != "working"} for key, demo in selected.items()}
            if identities != saved_selection or len(identities) != 63:
                raise ValueError("Training draws differ from the one-line control")
    cfg = allocate_run(root/"configs", "C_sft-grpo", "T64", "T63",
                       description=variant or "", notebook_feature="matched-warmup")
    rid = cfg.name
    Path("/content/t64-run-id.txt").write_text(rid)
    logs = root/"logs"/rid
    logs.mkdir(parents=True)
    write_json(cfg/"questions.json", dict(training=[r["id"] for r in rows], probe=[r["id"] for r in hold]))
    write_json(cfg/"structure.json", selected)
    state = dict(run_id=rid, gpu=torch.cuda.get_device_name(), base_revision=BASE_REVISION,
                 source_draws=SOURCE, source_sha256=DIGEST, train_seed=SEED, probe_seed=EVAL_SEED,
                 training_questions=len(rows), structure_examples=len(selected),
                 fit={}, probe={})
    if variant:
        state.update(comparison_run=control_run, equals_examples=sum(d["has_equals"] for d in selected.values()))
    else:
        state["linked_examples"] = sum(d["linked"] for d in selected.values())
    def status(stage):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(cfg/"run.json", state)
        print(rid, stage, flush=True)
    status("prepared")
    for arm in ((variant,) if variant else ARMS):
        target = root/"checkpoints"/rid/arm
        status("training " + arm)
        expect = reference_hash or state["fit"].get(ARMS[0], {}).get("initial_sha256")
        state["fit"][arm] = fit(arm, rows, selected, target, expect, placement_work)
        gc.collect()
        torch.cuda.empty_cache()
        status("sampling " + arm)
        records = []
        with (logs/(arm+".jsonl")).open("x") as stream:
            for row, item in draws(hold, EVAL_SEED, target):
                record = dict(**item, metrics=count_draws(row, item["text"]))
                records.append(record)
                stream.write(json.dumps(record)+"\n")
        state["probe"][arm] = summarize(records)
        if variant:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(target), local_files_only=True)
            state["format"] = {arm: format_summary(records, tok, report_band=(with_length or with_placement), maximum=report_max)}
            keys = [(r["id"], r["draw"]) for r in records]
            for control in control_arms:
                path = root / "logs" / control_run / (control + ".jsonl")
                saved = [json.loads(line) for line in path.read_text().splitlines()]
                if keys != [(r["id"], r["draw"]) for r in saved]:
                    raise ValueError("Mismatched control draws")
                state["format"][control] = format_summary(saved, tok, report_band=(with_length or with_placement), maximum=report_max)
        gc.collect()
        torch.cuda.empty_cache()
        status("verified " + arm)
    status("complete")
    return state


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--one-line", action="store_true")
    mode.add_argument("--natural-lines", action="store_true")
    mode.add_argument("--digit-weight", action="store_true")
    mode.add_argument("--final-newline", action="store_true")
    mode.add_argument("--length-band", action="store_true")
    mode.add_argument("--length-04", action="store_true")
    mode.add_argument("--wide-newline", action="store_true")
    mode.add_argument("--eos-double", action="store_true")
    mode.add_argument("--wide-band", action="store_true")
    mode.add_argument("--final-placement", action="store_true")
    mode.add_argument("--late-double", action="store_true")
    mode.add_argument("--equation-gate", action="store_true")
    mode.add_argument("--soft-gate", action="store_true")
    args = parser.parse_args()
    run(args.kit, args.one_line, args.natural_lines, args.digit_weight, args.final_newline, args.length_band, args.length_04, args.wide_newline, args.eos_double, args.wide_band, args.final_placement, args.late_double, args.equation_gate, args.soft_gate)
