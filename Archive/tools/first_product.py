"""Matched Q24 decoding constraint. Only the first multiplication left side is constrained."""
import torch


class FirstProduct:
    def __init__(self, tokenizer, force_zero):
        self.transitions = []
        def state():
            self.transitions.append({})
            return len(self.transitions) - 1

        def literal(text):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
                raise ValueError(f"Unsupported literal {text!r}")
            return ids

        def advance(start, text):
            for token in literal(text):
                end = state()
                self.transitions[start][token] = end
                start = end
            return start

        digits = []
        for value in range(10):
            token, = literal(str(value))
            digits.append(token)
        start, first = state(), state()
        self.transitions[start].update(dict.fromkeys(digits, first))
        self.transitions[first].update(dict.fromkeys(digits, first))
        tens = advance(first, " * ")
        ones, equals = state(), state()
        self.transitions[tens].update(dict.fromkeys(digits[1:], ones))
        self.transitions[ones].update(dict.fromkeys(digits[:1] if force_zero else digits, equals))
        self.free = advance(equals, " = ")

    def processor(self, width):
        states = []
        last_width = width - 1
        def mask(input_ids, scores):
            nonlocal states, last_width
            if input_ids.shape[1] != last_width + 1:
                raise ValueError("Expected sequential single-beam sampling")
            last_width += 1
            if last_width == width:
                states = [0] * len(scores)
            else:
                states = [self.free if s == self.free else self.transitions[s][t]
                          for s, t in zip(states, input_ids[:, -1].tolist(), strict=True)]
            if all(s == self.free for s in states):
                return scores
            out = scores.clone()
            for i, s in enumerate(states):
                if s != self.free:
                    allowed = list(self.transitions[s])
                    out[i].fill_(float("-inf"))
                    out[i, allowed] = scores[i, allowed]
            return out
        return mask
