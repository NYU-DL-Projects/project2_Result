"""Token-level layout for Q23 training rollouts. This grammar has no access to a question or label."""
import re

# A signed integer occupies each field. All questions share these literal separators.
SEPARATORS = (" * ", " = ", "\n", " * ", " = ", "\n", " + ", " = ", "\n", " - ", " = ", "\nFINAL: ")
INTEGER = r"[+-]?[0-9]+"
LAYOUT = re.compile(INTEGER + "".join(re.escape(s) + INTEGER for s in SEPARATORS))


class EquationLayout:
    def __init__(self, tokenizer, eos, pad):
        self.next = []
        self.pad = pad
        def state():
            self.next.append({})
            return len(self.next) - 1

        def literal(text):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
                raise ValueError(f"Tokenizer cannot represent the literal {text!r} losslessly")
            return ids

        def single(text):
            ids = literal(text)
            if len(ids) != 1:
                raise ValueError(f"Expected a single Qwen token for {text!r}")
            return ids[0]

        digits = [single(str(i)) for i in range(10)]
        signs = [single("-"), single("+")]
        start = state()
        for separator in (*SEPARATORS, None):
            first_digit, after_digit = state(), state()
            for digit in digits:
                self.next[start][digit] = after_digit
                self.next[first_digit][digit] = after_digit
                self.next[after_digit][digit] = after_digit
            for sign in signs:
                self.next[start][sign] = first_digit
            if separator is None:
                end = state()
                for token in eos:
                    self.next[after_digit][token] = end
                    self.next[end][token] = end
                self.next[end][pad] = end
                self.end = end
            else:
                current = after_digit
                for token in literal(separator):
                    if token in self.next[current]:
                        raise ValueError("Ambiguous digit/structure boundary")
                    nxt = state()
                    self.next[current][token] = nxt
                    current = nxt
                start = current

    def processor(self, prompt_width):
        import torch
        grammar = self.next
        states = []
        previous_width = prompt_width - 1

        def mask(input_ids, scores):
            nonlocal states, previous_width
            width = input_ids.shape[1]
            if width != previous_width + 1:
                raise RuntimeError("Q23 requires sequential single-beam sampling")
            previous_width = width
            if width == prompt_width:
                states = [0] * len(scores)
            else:
                states = [grammar[s][t] for s,t in zip(states,input_ids[:,-1].tolist(),strict=True)]
            rows, tokens = [], []
            for row, s in enumerate(states):
                allowed = grammar[s]
                rows.extend([row]*len(allowed))
                tokens.extend(allowed)
            indices = (torch.tensor(rows,device=scores.device),torch.tensor(tokens,device=scores.device))
            filtered = torch.full_like(scores, float("-inf"))
            filtered[indices] = scores[indices]
            return filtered

        return mask
