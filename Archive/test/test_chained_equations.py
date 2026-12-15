from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

archive=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(archive/"tools"),str(archive/"project2_starterkit")]
from chained_equations import advances, masked_chain_example, product_only, relaxed_trace


class CharTokenizer:
    eos_token_id=1
    def apply_chat_template(self,*args,**kwargs):
        return [0]
    def __call__(self,text,**kwargs):
        return SimpleNamespace(input_ids=list(range(2,2+len(text))),offset_mapping=[(i,i+1) for i in range(len(text))])


class ChainFormats(unittest.TestCase):
    def test_accepts_work_without_testing_arithmetic(self):
        for work in ["12 * 34 - 5 = 1 - 5 = 7","12 * (30 + 4) = 12 * 30 + 12 * 4", "2 + 3 = 100\n100 - 1 = 3"]:
            self.assertTrue(relaxed_trace(work+"\nFINAL: -4"))
        for work in ["2 = 2 = 2","2+3 == 5","2 ** 3 = 8","2+3 = xx()","2+3=5;","2 * (3+1 = 8","2+ = 9"]:
            self.assertFalse(relaxed_trace(work+"\nFINAL: 1"))
    def test_mask_keeps_operators_and_final(self):
        text="-12 * (3 - -4) = 90 - 7 = 85\nFINAL: -20"
        self.assertTrue(relaxed_trace(text))
        labels=masked_chain_example(CharTokenizer(),"12 * 34 - 5",text)["labels"][1:-1]
        self.assertEqual("".join(ch for ch,label in zip(text,labels) if label!=-100)," * ( - ) =  -  = \nFINAL: -20")
    def test_last_product_uses_only_generated_values(self):
        self.assertTrue(product_only("17 * 95 - 35","17 * 95 = 999\nFINAL: 999"))
        self.assertFalse(product_only("17 * 95 - 35","17 * 95 = 999\n999 - 35 = 2\nFINAL: 2"))
    def test_registered_gate(self):
        def m(overall,hard): return dict(all=dict(correct=overall),hard_correct=hard)
        self.assertTrue(advances(m(250,20),m(250,21)))
        self.assertFalse(advances(m(250,20),m(249,21)))
        self.assertFalse(advances(m(250,20),m(255,20)))
