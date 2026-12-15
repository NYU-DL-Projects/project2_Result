from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from types import SimpleNamespace
import unittest

from branch_credit import first_branches, clipped_branch_loss, branch_trainer


class BranchCreditTests(unittest.TestCase):
    def test_shared_tokens_receive_no_extra_credit(self):
        d=first_branches([[2,8],[2,8],[2,9],[2,9]], [1,1,0,0])
        self.assertEqual([(v["position"],v["rows"],v["weight"]) for v in d],
                         [(1,[0,1],.5),(1,[2,3],-.5)])
        self.assertFalse(first_branches([[1],[2],[3]], [0,0,0]))
        self.assertFalse(first_branches([[1,2],[1,2]], [1,1]))

    def test_equal_success_rates_at_first_fork_move_credit_downstream(self):
        d=first_branches([[1,3],[1,4],[2,3],[2,4]], [0,1,1,0])
        self.assertEqual([x["position"] for x in d], [1]*4)
        self.assertEqual([x["weight"] for x in d], [-.5,.5,.5,-.5])

    def test_clipping_and_padding_sentinels(self):
        import torch
        new=torch.tensor([[0.,1.],[0.,-1.],[0.,0.]], requires_grad=True)
        old=torch.zeros_like(new)
        value=clipped_branch_loss(new,old,torch.tensor([1,1,-1]),torch.tensor([.5,-.5,0.]),.2,.28)
        self.assertAlmostEqual(value.item(),-(.5*1.28-.5*.8)/3,places=6)
        value.backward()
        self.assertTrue(torch.equal(new.grad,torch.zeros_like(new)))
        new=torch.zeros(3,2,requires_grad=True)
        clipped_branch_loss(new,None,torch.tensor([1,0,-1]),torch.tensor([.5,-.5,0.]),.2,.28).backward()
        self.assertTrue(torch.allclose(new.grad,torch.tensor([[0.,-1/6],[1/6,0.],[0.,0.]])))

    def test_tracker_alignment_and_reordered_loss(self):
        import torch
        tracker=SimpleNamespace(records=[])
        class NumericBatch:
            num_generations=4
            beta=0
            args=SimpleNamespace(delta=None,use_liger_loss=False)
            accelerator=SimpleNamespace(num_processes=1)
            epsilon_low=.2
            epsilon_high=.28
            def _generate_and_score_completions(self,inputs):
                tracker.records.append(dict(rewards=[1.,1.,.1,.1]))
                return dict(prompt_ids=torch.tensor([[1]]*4),completion_ids=torch.tensor([[2,8],[2,8],[2,9],[2,9]]),
                            completion_mask=torch.ones((4,2),dtype=torch.int64),old_per_token_logps=None)
            def _get_per_token_logps(self,values):
                return values
            def _compute_loss(self,model,inputs):
                self._get_per_token_logps(inputs["values"])
                return inputs["values"].sum()*0.
        worker=branch_trainer(NumericBatch,tracker)()
        batch=worker._generate_and_score_completions([])
        perm=torch.tensor([2,0,3,1])
        batch={k:v[perm] if v is not None else None for k,v in batch.items()}
        batch["values"]=torch.zeros(4,2,requires_grad=True)
        worker._compute_loss(None,batch).backward()
        self.assertTrue(torch.equal(batch["branch_positions"],torch.ones(4,dtype=torch.int64)))
        self.assertTrue(torch.allclose(batch["values"].grad[:,1],torch.tensor([1.,-1.,1.,-1.])/16))
        self.assertIsNone(worker._branch_logp)
        self.assertEqual(len(tracker.records[0]["branch_decisions"]),2)
