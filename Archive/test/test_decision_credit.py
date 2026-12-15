from pathlib import Path
import sys
import unittest
import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "tools"), str(root / "project2_starterkit"), str(root / "test")]
from branch_odds import BranchOdds
from decision_credit import FirstDecisionCredit
from opening_signal import opening_choice, split_premium
from test_branch_odds import Tokenizer


class DecisionCreditTests(unittest.TestCase):
    def test_only_first_choice_gradient_changes(self):
        ids = torch.tensor([[4, 2, 10, 11, 7, 0, 12, 11, 8],
                            [4, 2, 10, 11, 7, 3, 15, 11, 2],
                            [4, 2, 10, 11, 7, 0, 12, 11, 9]])
        active = [True, True, False]
        logits = torch.randn(3, 9, 16, generator=torch.Generator().manual_seed(4), requires_grad=True)
        reference = logits.detach().clone().requires_grad_()
        def logps(value):
            return value.log_softmax(-1).gather(2, ids[:, :, None]).squeeze(2)
        policy = FirstDecisionCredit(Tokenizer(), 2.5)
        trial = policy.logps(logits, ids, logps(logits), active)
        control = BranchOdds(Tokenizer(), 2.5).logps(reference, ids, logps(reference), active)
        torch.testing.assert_close(trial, control)
        trial.sum().backward()
        control.sum().backward()
        expected = reference.grad.clone()
        expected[:2, 5] *= 16
        torch.testing.assert_close(logits.grad, expected)
        self.assertEqual(policy.audit["first_choice_gradient"], {"backward_calls": 1, "positions": 2})

    def test_source_digits_and_final_label_only(self):
        question = "42 * 73 - 15"
        completion = "42 * 70 = 7\n42 * 3 = 12\n7 + 12 = 91\n91 - 15 = 3051\nFINAL: 3051"
        self.assertEqual(split_premium(question, completion, 3051), 2.0)
        self.assertLess(split_premium(question, completion, 11), 1.0)
        self.assertIs(opening_choice(question, "42 * 70 = 7"), True)
        self.assertIs(opening_choice(question, "42*73 = 7"), False)
        self.assertIsNone(opening_choice(question, "7 * 3 = 7"))
