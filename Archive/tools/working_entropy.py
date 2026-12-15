"""Choose generated tokens for GRPO credit using uncertainty and the response's syntax."""
from math import ceil

FRACTIONS = {"global20": 0.20, "global10": 0.10, "working10": 0.10}
POLICIES = tuple(FRACTIONS)
SPECIAL_TOKENS = {"<|im_end|>", "<|im_start|>", "<|endoftext|>"}


def byte_decoder():
    """Invert the ByteLevel alphabet used by Qwen's tokenizer."""
    visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
    mapping = {chr(value): value for value in visible}
    hidden = (value for value in range(256) if value not in visible)
    mapping.update({chr(256 + index): value for index, value in enumerate(hidden)})
    return mapping


DECODER = byte_decoder()


def rhs_digits(tokens):
    """Mark digit tokens after '=' on the same line and before the first literal 'FINAL:'."""
    body = b""
    eligible = []
    for token in tokens:
        piece = b"" if token in SPECIAL_TOKENS else bytes(DECODER[c] for c in token)
        leading_space = piece[:len(piece) - len(piece.lstrip())]
        before_digit = body + leading_space
        current_line = before_digit.rsplit(b"\n", 1)[-1]
        eligible.append(
            piece.strip().isdigit() and b"=" in current_line and b"FINAL:" not in before_digit
        )
        body += piece
    return eligible


def weights_for(tokens, entropy, mode):
    """Spread half the nominal weight over all tokens and half over the chosen positions."""
    import torch

    if mode not in FRACTIONS or not tokens or entropy.ndim != 1 or entropy.numel() != len(tokens):
        raise ValueError("Expected a known position policy and one entropy per emitted token")
    if not torch.isfinite(entropy).all():
        raise ValueError("Token entropy must be finite")
    count = ceil(len(tokens) * FRACTIONS[mode])
    ranking = torch.argsort(entropy, descending=True, stable=True)
    if mode == "working10":
        eligible = torch.tensor(rhs_digits(tokens), device=entropy.device)
        priority = eligible[ranking]
        ranking = torch.cat((ranking[priority], ranking[~priority]))
    chosen = ranking[:count]
    weights = torch.full_like(entropy, 0.5)
    weights[chosen] += 0.5 * len(tokens) / count
    return weights, sorted(chosen.tolist())
