"""Check the T48 reward and loss mask without a GPU."""
from pathlib import Path
import sys
import unittest
from hashlib import sha256
import json
import ast

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
from chain_reward import score_group, trace_level
from chain_pair import masked_example, balanced_examples, SETTINGS
from group_recipes import training_pool, holdout_ids
from group_workflow import read_rows


class ChainPair(unittest.TestCase):
    def test_table(self):
        expr = "17 * 23 - 12"
        texts = ["", "FINAL: 7", "17*23-12=99-12=7\nFINAL: 7",
                 "17*23=99\n99-12=7\nFINAL: 7", "FINAL: 379"]
        self.assertEqual(score_group("chain-structure", expr, 379, texts)[0], [0,.1,.15,.2,1])
        self.assertEqual(score_group("chain-reference", expr, 379, texts)[0], [0,.1,.1,.1,1])
        self.assertEqual(trace_level(expr, "17*20=40\n17*3=7\n40+7=11\n11-12=8\nFINAL: 8"), 2)
        for text in ["17*23=9\n99-12=3\nFINAL: 3", "17*23=9\n9-12=30\nFINAL: 3",
                     "9=9\n9=9\nFINAL: 9", "17*23=9\n9-22=6\nFINAL: 6"]:
            self.assertEqual(trace_level(expr,text),0)
        self.assertEqual(trace_level("(31 - 44) * 5", "31-44=-2\n-2*5=-1\nFINAL: -1"),2)
        self.assertEqual(trace_level("35 + 4 * 6", "4*6=0\n35+0=9\nFINAL: 9"),2)
        self.assertEqual(trace_level("35 + 22", "35+22=9\nFINAL: 9"),0)

    def test_mask_and_training_split(self):
        class Tok:
            eos_token_id=999
            def apply_chat_template(self,*args,**kwargs): return [888]
            def encode(self,text,**kwargs): return list(text.encode())
        ex=masked_example(Tok(),dict(expression="12 * 23 - 11",working="12*20=8",answer="265"))
        labels=[t for t in ex["labels"] if t!=-100]
        self.assertEqual(labels,[*b"265",999])
        self.assertEqual(ex["input_ids"][-len(labels):],labels)
        rows=read_rows(ARCHIVE/"project2_starterkit/train.csv")
        ids=training_pool(rows,SETTINGS.prompt)
        self.assertEqual(len(ids),1500)
        self.assertTrue(set(ids).isdisjoint(holdout_ids(rows)))
        with self.assertRaises(ValueError):balanced_examples(rows,[])

    def test_notebook_helper_hashes(self):
        n=json.loads(next((ARCHIVE / "outdate/C").glob("C_*-T48-fromT35*")).read_text())
        setup=ast.parse("".join(n["cells"][3]["source"]))
        hashes=next(ast.literal_eval(x.value) for x in setup.body if isinstance(x,ast.Assign)
                    and getattr(x.targets[0],"id","")=="TOOL_HASHES")
        historical = {"group_model.py": "1c977f3ab9ec1c4407bd8cebfb6192069e4464d572e99e5d00144bc275f56f41",
                      "group_recipes.py": "0331ce050ecc34d71ab5bdfac89bda5e04d7c490a3d063c31640fdd48a9b3db4",
                      "group_workflow.py": "14cef5cb26200a550782a49bfedbf7d17ab2161652bab4296850c70beeb35c4e"}
        for name,digest in hashes.items():
            self.assertEqual(historical.get(name, sha256((ARCHIVE/"tools"/name).read_bytes()).hexdigest()), digest)
