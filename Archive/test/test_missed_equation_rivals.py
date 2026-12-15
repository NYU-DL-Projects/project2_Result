from pathlib import Path
import sys
import unittest
import torch
a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/'tools'),str(a/'project2_starterkit')]
from test_branch_odds import Tokenizer
from missed_equation_rivals import EquationRival
from missed_equation_grpo import compare, passes, error_rows


class TestErrorExploration(unittest.TestCase):
    def test_generation_matches_shuffled_replay_and_keeps_solved_questions_ordinary(self):
        p=EquationRival(Tokenizer(),2.5)
        ids=torch.tensor([[4,2,10,11,7,0,12,11,8,3,13,11,4,5,12,11,1,8,15,2,12,11,6,0,13,11,5,12,11,4]]*16)
        target=[True]*8+[False]*8
        p.rollout_errors=target
        raw=torch.randn(16,ids.size(1),16,generator=torch.Generator().manual_seed(23))
        terms=[]
        from mixed_opening import MixedOpening
        for j in range(ids.size(1)):
            base=MixedOpening.processor(p,[True]*16,0,ids[:,:j],raw[:,j])
            alt=p.processor([True]*16,0,ids[:,:j],raw[:,j])
            torch.testing.assert_close(base[8:],alt[8:])
            torch.testing.assert_close(base[:2],alt[:2])
            terms.append(alt.log_softmax(1).gather(1,ids[:,j:j+1]))
        sampled=torch.cat(terms,1)
        p.rollout_errors=None
        order=torch.randperm(16,generator=torch.Generator().manual_seed(251))
        for ix in order.chunk(2):
            p.replay_native=ix%8>=4
            p.replay_slot=torch.where(ix<8,ix%8,-1)
            z,ys=raw[ix],ids[ix]
            ordinary=z.log_softmax(-1).gather(-1,ys[:,:,None]).squeeze(-1)
            replay=p.logps(z,ys,ordinary,[True]*len(ix))
            torch.testing.assert_close(sampled[ix],replay)
        self.assertGreater(p.audit['one_rival']['events'],0)

    def test_coverage_uses_distinct_questions_and_comparisons_use_within_group_draws(self):
        q="42 * 73 - 15"
        row=dict(id="1",expression=q,answer="61")
        def t(s,n):
            return f"42 * 70 = 111\n42 * 3 = 222\n111 + 222 = {s}\n{s} - 15 = {n}\nFINAL: {n}"
        miss,hit=t("510","71"),t("520","61")
        errors,previous=error_rows([row],[dict(id="1",completion=miss,prediction=71)])
        a=[dict(expression=q,texts=[miss]*8)]*4
        b=[dict(expression=q,texts=[miss]*4+[hit]*4)]*4
        r=compare(errors*4,a,b,previous)
        self.assertEqual((r['gained'],r['lost'],r['informative_questions']),(1,0,1))
        self.assertEqual(r['rival_totals']['correct_linked'],16)
        r["exact_priority_violations"]=0
        self.assertFalse(passes(r))
        with self.assertRaises(ValueError):compare(errors*3,a[:3],b[:3],previous)
