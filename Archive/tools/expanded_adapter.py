"""Increase only the MLP LoRA rank while preserving the trained rank-one update."""
from copy import deepcopy

from group_recipes import MLP_TARGETS, prompt_for


def expand_adapter(base, tokenizer, settings, source, examples):
    import torch
    from peft import PeftModel

    model = PeftModel.from_pretrained(base, str(source), adapter_name="parent")
    original = model.peft_config["parent"]
    if (original.r != 1 or original.lora_alpha != settings.alpha or original.rank_pattern
            or original.alpha_pattern or original.use_rslora or original.use_dora
            or set(original.target_modules) != set(settings.targets)):
        raise ValueError("The parent adapter does not match the ordinary rank-one T48 configuration")
    expanded = deepcopy(original)
    expanded.inference_mode = False
    expanded.rank_pattern = {name: 2 for name in MLP_TARGETS}
    expanded.alpha_pattern = {name: 2 * original.lora_alpha for name in MLP_TARGETS}
    model.add_adapter("default", expanded)
    mlp = other = 0
    with torch.no_grad():
        for path, layer in model.named_modules():
            if "parent" not in getattr(layer, "lora_A", {}):
                continue
            a, b = layer.lora_A["parent"].weight, layer.lora_B["parent"].weight
            wider_a, wider_b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
            is_mlp = path.rsplit(".", 1)[-1] in MLP_TARGETS
            rank = 2 if is_mlp else 1
            if wider_a.shape != (rank, a.shape[1]) or wider_b.shape != (b.shape[0], rank):
                raise ValueError(f"Unexpected rank or width at {path}")
            # PEFT can create an added adapter in the frozen base's bf16 dtype,
            # whereas the loaded trained adapter is fp32. Copy only after matching precision.
            wider_a.data = wider_a.data.to(a.dtype)
            wider_b.data = wider_b.data.to(b.dtype)
            wider_a[:1].copy_(a)
            wider_b[:, :1].copy_(b)
            if is_mlp:
                wider_b[:, 1:].zero_()
                if torch.count_nonzero(wider_a[1:]).item() == 0:
                    raise ValueError(f"Extra input row at {path} cannot receive gradients")
                mlp += 1
            else:
                other += 1
            if (not torch.equal(wider_a[:1], a) or not torch.equal(wider_b[:, :1], b)
                    or torch.count_nonzero(wider_b[:, 1:]).item() or layer.scaling["default"] != layer.scaling["parent"]):
                raise ValueError(f"Initial contribution mismatch at {path}: "
                                 f"A equal={torch.equal(wider_a[:1], a)}, B equal={torch.equal(wider_b[:, :1], b)}, "
                                 f"extra nonzero={torch.count_nonzero(wider_b[:, 1:]).item()}, "
                                 f"scales={layer.scaling['parent']}/{layer.scaling['default']}")
    if (mlp, other) != (72, 96):
        raise ValueError(f"Unexpected expanded and unchanged projection counts: {mlp}, {other}")

    texts = [tokenizer.apply_chat_template(prompt_for(row["expression"], settings.prompt),
             add_generation_prompt=True, tokenize=False) for row in examples]
    tokens = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    def next_logits(name):
        model.set_adapter(name)
        model.eval()
        with torch.inference_mode():
            return model(**tokens, use_cache=False).logits[:, -1, :].float()
    before = next_logits("parent")
    after = next_logits("default")
    max_difference = (before - after).abs().max().item()
    agreement = before.argmax(-1).eq(after.argmax(-1)).sum().item()
    if not torch.isfinite(after).all() or agreement != len(examples):
        raise ValueError(f"Initial next-token agreement {agreement}/{len(examples)}, max logit change {max_difference}")
    model.delete_adapter("parent")
    model.set_adapter("default")
    count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            if not any(key in name for key in (".lora_A.default.", ".lora_B.default.")):
                raise ValueError(f"Unexpected trainable parameter {name}")
            count += param.numel()
    if count != settings.trainable_count or count != 964608:
        raise ValueError(f"Unexpected parameter count {count}")
    model.train()
    return model, count, dict(expanded_mlp=mlp, unchanged_attention=other, extra_columns_zero=True,
                              parent_scaling_preserved=True, trainable=count, probe_ids=[r["id"] for r in examples],
                              max_next_logit_difference=max_difference, greedy_next_token_agreement=agreement)
