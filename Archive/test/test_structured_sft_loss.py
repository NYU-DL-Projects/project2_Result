import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/"tools"),str(a/"project2_starterkit")]
from structured_sft_loss import decision_sites, make_example, objective, working_prefix


class CharTokenizer:
    eos_token_id=127

    def __call__(self,text,**kwargs):
        return SimpleNamespace(input_ids=[ord(c) for c in text],offset_mapping=[(i,i+1) for i in range(len(text))])


class TestReuseSFT(unittest.TestCase):
    q="12 * 72 - 93"

    def test_useful_copy_does_not_require_arithmetic(self):
        lines=["12 * 70 = 811","12 * 2 = 19","811 + 19 = 44","44 - 93 = 3"]
        text="\n".join(lines)+"\n"
        _,reuse,repeat=decision_sites(text,self.q)
        self.assertEqual(repeat,[])
        self.assertEqual([text[:c].splitlines()[-1] for c,k in reuse],["12 * 2","811 + 19","44 - 93"])
        self.assertTrue(all(k=="equals" for c,k in reuse))
        _,reuse,repeat=decision_sites("12 * 72 = 2\n2 - 93 = 1\n",self.q)
        self.assertEqual((reuse,repeat),([],[]))

    def test_formula_identity_and_carried_numbers(self):
        s="12 * 70 = 840\n12 * 2 = 24\n 70 × 12 = 840\n24 + 840 = 864\n864 - 93 = 771\n"
        _,reuse,repeat=decision_sites(s,self.q)
        self.assertEqual(len(repeat),1); self.assertEqual(len(reuse),3)
        self.assertFalse(set(reuse)&set(repeat))
        self.assertEqual(len(decision_sites("12 * 70 = 840\n12 * 70 = 841",self.q)[2]),1)
        self.assertFalse(decision_sites("12\n12\n12\n",self.q)[2])
        self.assertFalse(decision_sites("84 - 12 = 72\n12 - 84 = 72",self.q)[2])

    def test_no_competing_digit_labels_or_terminal_site(self):
        tok=CharTokenizer();draft="12 * 70 = 811\n12 * 2 = 19\n12 * 2 = 19\nFINAL: 999"
        x=make_example(tok,[4,5],draft,771,self.q)
        self.assertEqual(x["ids"][x["final_start"]:],list(map(ord,"FINAL: 771"))+[127])
        self.assertEqual(len(x['reuse']),1);self.assertEqual(len(x['repeat']),1)
        self.assertTrue(all(pos<x['final_start']-1 for k in ('structure','reuse','repeat') for pos,_ in x[k]))
        self.assertTrue(all(kind=="equals" for k in ('repeat','reuse') for _,kind in x[k]))
        self.assertFalse(set(x['structure'])&set(x['repeat']))
        self.assertEqual(working_prefix(draft),draft.split("\nFINAL")[0])

    def test_gradients_at_reuse_and_repeat_sites(self):
        tok=CharTokenizer(); draft="12 * 70 = 811\n12 * 2 = 19\n2 * 12 = 19\n"
        x=make_example(tok,[4,5],draft,771,self.q)
        cats={"integer_start":list(range(48,58)),"mul":[42],"add":[43],"sub":[45],"equals":[61],"break:":[10]}
        scores=torch.zeros(1,len(x['ids']),128,requires_grad=True)
        delta=objective(scores,[x],cats,"reuse-repeat")-objective(scores,[x],cats,"structure")
        delta.backward()
        self.assertLess(scores.grad[0,x['reuse'][0][0],61].item(),0)
        self.assertGreater(scores.grad[0,x['repeat'][0][0],61].item(),0)
        self.assertLess(scores.grad[0,x['final_start']-1:].abs().max().item(),1e-7)
        y=make_example(tok,[4,5],"",771,self.q)
        self.assertEqual(y['reuse']+y['repeat']+y['structure'],[])
        self.assertTrue(torch.isfinite(objective(scores,[y],cats,"reuse-repeat")))
