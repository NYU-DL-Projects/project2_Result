"""Exercise syntax-only token credit and matching of the two T57 arms."""
import sys
import unittest
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE/"tools"), str(ARCHIVE/"project2_starterkit")]
from product_credit import product_positions, schedule_for, token_weights
from group_recipes import TEMPLATES, template_of


class ProductCredit(unittest.TestCase):
    def test_only_first_generated_product_digits(self):
        for result in ("15", "9999", "0"):
            tokens = ["Ġ", "2", "Ġ*", "Ġ", "7", "Ġ=", "Ġ", "-", *result, "Ċ",
                      "8", "Ġ-", "Ġ", "2", "Ġ=", "Ġ", "6", "Ċ", "FINAL", ":", "6"]
            self.assertEqual("".join(tokens[i] for i in product_positions(tokens)), result)
        for text in ("FINAL: 12", "4 + 7 = 5\n2 * 7 = 14", "2 * 7 = 2.5"):
            self.assertEqual(product_positions(list(text)), [])
        self.assertEqual(product_positions(["2", "*", "7", "=1", "4", "Ċ"]), [4])

    def test_relative_credit_preserves_each_completion_weight(self):
        import torch
        valid = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]])
        marked = torch.tensor([[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
        weights = token_weights(valid, marked)
        torch.testing.assert_close((weights * valid).sum(1), valid.sum(1).float())
        self.assertEqual(weights[0, 1], 2 * weights[0, 0])
        self.assertTrue((weights[1, :2] == 1).all())
        for advantage in (-1., 0., 1.):
            logp = torch.zeros(valid.shape, requires_grad=True)
            logp.register_hook(lambda grad: grad * weights)
            (logp * advantage * valid).sum().backward()
            torch.testing.assert_close(logp.grad, advantage * valid * weights)

    def test_schedule_depends_only_on_expression(self):
        expressions = [f"{n} * 23 - 17" for n in range(11, 32)] + [f"{n} + 17" for n in range(11, 32)]
        first = schedule_for(dict.fromkeys(expressions, 0))
        self.assertEqual(first, schedule_for(dict.fromkeys(reversed(expressions), 1000)))
        self.assertEqual(len(first), 75)
        for batch in first:
            self.assertEqual(len(set(batch)), 8)
            self.assertEqual(sum(template_of(q) == TEMPLATES[-1] for q in batch), 4)
