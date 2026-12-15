from pathlib import Path
import sys
import unittest

import torch

a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a / "tools"), str(a / "project2_starterkit")]
from linked_outcome import digit_suffix, extra_loss
from written_digit_forks import fork_positions, position_weights, result_digits


class WrittenForkTests(unittest.TestCase):
    question = "24 * 73 - 18"

    @staticmethod
    def example(first, final):
        return f"24 * 70 = {first}\n24 * 3 = 6\n{first} + 6 = 7\n7 - 18 = {final}\nFINAL: {final}"

    def test_branch_positions_do_not_depend_on_gold_or_calculated_products(self):
        a, b = self.example(51, 100), self.example(54, 99)
        group = [a, b] * 3 + ["FINAL: 100", "FINAL: 99"]
        d, diffuse, fork = fork_positions(self.question, group, 100)
        self.assertEqual(fork, [[1]] * 6 + [[], []])
        self.assertEqual(d, [1., -1.] * 3 + [0., 0.])
        self.assertGreater(len(diffuse[0]), 1)
        reverse, full, narrow = fork_positions(self.question, group, 99)
        self.assertEqual((full, narrow), (diffuse, fork))
        self.assertEqual(reverse, [-v for v in d])
        self.assertEqual(fork_positions(self.question, [a] * 8, 100)[0], [0.] * 8)
        for q in ["24 + 73", "24 * 70 - 18"]:
            self.assertEqual(fork_positions(q, group, 100)[0], [0.] * 8)
        self.assertEqual(result_digits("2 * 3 = -45\n45 + 1 = 46\nFINAL: 46").keys(), {0, 1, 5, 6})

    def test_replay_preserves_total_weight_and_ignores_copied_operands_final_and_padding(self):
        group = [self.example(51, 100), self.example(54, 99)] * 4
        rows = [[int(c) if c in "0123456789" else 10 if c == "=" else 11 for c in t] for t in group]
        width = max(map(len, rows)) + 1
        ids = torch.tensor([row + [0] * (width - len(row)) for row in rows])
        used = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
        digits = torch.arange(10)
        mask = digit_suffix(ids, used, digits, torch.tensor([10]))
        kwargs = (self.question, group, 100, ids, mask, digits)
        d, diffuse = position_weights(*kwargs, concentrate=False)
        df, fork = position_weights(*kwargs, concentrate=True)
        self.assertEqual(d, df)
        torch.testing.assert_close(diffuse.sum(1), torch.full((8,), 8.))
        torch.testing.assert_close(fork.sum(1), diffuse.sum(1))
        self.assertTrue(torch.all(fork.ne(0).sum(1) == 1))
        self.assertTrue(torch.all(diffuse[~used.bool()] == 0))
        for i, text in enumerate(group):
            self.assertEqual(int(diffuse[i, text.index("FINAL:"):].count_nonzero()), 0)
        logp = torch.randn_like(fork, requires_grad=True)
        order = torch.tensor([7,0,4,6,1,3,5,2])
        advantage = torch.tensor(d)
        extra_loss(logp[order], advantage[order], fork[order], used[order]).backward()
        torch.testing.assert_close(logp.grad, -advantage[:, None] * fork / used.sum())


if __name__ == "__main__":
    unittest.main()
