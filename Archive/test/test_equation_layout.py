import sys
import unittest
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE/"tools"),str(ARCHIVE/"project2_starterkit")]
from equation_layout import EquationLayout, LAYOUT, SEPARATORS
from layout_sampling import summarize
from place_value import linked_styles

class Characters:
    def encode(self, s, **kwargs):
        return list(map(ord,s))

    def decode(self, ids, **kwargs):
        return "".join(map(chr,ids))

class LayoutTest(unittest.TestCase):
    def test_free_numbers_and_fixed_separators(self):
        grammar = EquationLayout(Characters(), {0}, 0)
        values = ["12","70","999","12","2","-9","999","-9","+123","+123","93","5","5"]
        text = values[0]+"".join(s+v for s,v in zip(SEPARATORS,values[1:],strict=True))
        self.assertIsNotNone(LAYOUT.fullmatch(text))
        state=0
        for char in text:
            state=grammar.next[state][ord(char)]
        self.assertEqual(grammar.next[state][0],grammar.end)
        self.assertNotIn(0,grammar.next[0])
        self.assertNotIn(ord("="),grammar.next[0])

    def test_per_row_logits_and_padding(self):
        import torch
        grammar=EquationLayout(Characters(),{0},0)
        mask=grammar.processor(1)
        raw=torch.arange(128,dtype=torch.float).repeat(2,1)
        prompts=torch.tensor([[65],[66]])
        initial=mask(prompts,raw)
        self.assertTrue(torch.isfinite(initial[:,ord("8")]).all())
        self.assertTrue(torch.isneginf(initial[:,ord(" ")]).all())
        second=mask(torch.tensor([[65,ord("7")],[66,ord("-")]]),raw)
        self.assertEqual(second[0,32],32)
        self.assertTrue(torch.isneginf(second[1,32]))
        self.assertTrue(torch.equal(second[:,ord("2")],raw[:,ord("2")]))

    def test_symbolic_progress_and_cap(self):
        q="12 * 72 - 93"
        text="12 * 70 = 811\n12 * 2 = 19\n811 + 19 = 44\n44 - 93 = 771\nFINAL: 771"
        partial=set()
        self.assertTrue(linked_styles(q,text,progress=partial))
        self.assertEqual(partial,{"both","added","subtracted"})
        rec=[dict(expression=q,draw=i,completion=text,tokens=48,finished=True) for i in range(8)]
        result,qualifying=summarize(rec,{q:771},True)
        self.assertEqual(result["distinct"]["joint"],1)
        self.assertEqual(result["counts"]["joint"],8)
        self.assertEqual(list(qualifying),[q])
        no_carry=text.replace("811 + 19","811 + 20")
        flags=set()
        self.assertFalse(linked_styles(q,no_carry,progress=flags))
        self.assertEqual(flags,{"both"})
        rec[0].update(completion=text.split("FINAL:")[0],tokens=128,finished=False)
        result,_=summarize(rec,{q:771},True)
        self.assertEqual(result["counts"]["subtracted"],8)
        self.assertEqual(result["counts"]["joint"],7)
