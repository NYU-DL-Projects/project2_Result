"""Check Q30's self-check probe without a model: the inserted head, the minuend it compares against, the counts."""

import ast
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]

import fill_in
import verify_probe as vp

T61_TRACE = "57 * 70 = 3990\n57 * 9 = 513\n3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481"
T116_TRACE = "57 * 70 = 3990\n57 * 9 = 513\n3990 + 513 = 4503\n4503 - 100 = 4403\n100 - 22 = 78\n4403 + 78 = 4481\nFINAL: 4481"
ONE_LINE = "31 * 60 = 1860\n1860 - 33 = 1827\nFINAL: 1827"


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "<chat>"


class VerifyProbe(unittest.TestCase):
    def test_module_computes_nothing(self):
        for node in ast.walk(ast.parse(inspect.getsource(vp))):
            if isinstance(node, (ast.BinOp, ast.AugAssign)):  # Counting (`+= 1`) and path joins (`/`) only.
                self.assertNotIsInstance(node.op, (ast.Mult, ast.Sub, ast.Pow, ast.FloorDiv, ast.Mod, ast.MatMult))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {"eval", "exec", "sum", "abs", "pow", "divmod", "max", "min"})
                if node.func.id == "int":
                    self.assertEqual(ast.unparse(node.args[0]), "row['answer']")  # The label, for the report only.

    def test_check_head_copies_the_answer_and_the_subtrahend(self):
        for trace, expression in ((T61_TRACE, "57 * 79 - 22"), (T116_TRACE, "57 * 79 - 22"), (ONE_LINE, "31 * 60 - 33")):
            with self.subTest(trace=trace[:20]):
                prefix, minuend, answer = vp.check_prefix(expression, trace)
                final = trace.rsplit("FINAL: ", 1)[1]
                self.assertEqual(answer, final)
                self.assertTrue(prefix.endswith(f"\n{final} + {expression.split(' - ')[1]} = "))
                self.assertNotIn("FINAL", prefix)
                self.assertEqual(minuend, {T61_TRACE: "4503", T116_TRACE: "4503", ONE_LINE: "1860"}[trace])
        self.assertIsNone(vp.check_prefix("57 * 79 - 22", "57 * 79 = 4503\nFINAL: 4481"))  # No subtraction line.
        self.assertIsNone(vp.check_prefix("57 * 79 - 22", "4503 - 22 = 4481"))  # No FINAL line.

    def test_probe_and_counts(self):
        rows = [{"id": "a", "expression": "57 * 79 - 22", "answer": "4481"},
                {"id": "b", "expression": "57 * 79 - 22", "answer": "4481"},
                {"id": "c", "expression": "31 * 60 - 33", "answer": "1827"},
                {"id": "d", "expression": "31 * 60 - 33", "answer": "1827"}]
        drafts = [(T61_TRACE, True), (T116_TRACE.replace("4481", "4581"), True), (ONE_LINE, True),
                  ("31 * 60 = 1860\nFINAL: 1827", True)]
        # Right and agreeing; wrong and disagreeing; right and agreeing on the one-line product.
        checks = [("4503\nFINAL: 4481", True), ("4603\n", True), ("1860\n", True)]
        script = iter([drafts, checks])
        with patch.object(vp, "_generate", lambda *args: next(script)):
            records = vp.probe(None, FakeTokenizer(), rows)
        counts = vp.summarize(records, {row["id"]: row["answer"] for row in rows})
        self.assertEqual([r["check"] for r in records], ["4503", "4603", "1860", None])
        self.assertEqual(counts["right answer, check agrees"], 2)
        self.assertEqual(counts["wrong answer, check disagrees"], 1)
        self.assertEqual(counts["right answer, no check"], 1)  # No subtraction line to compare against.


if __name__ == "__main__":
    unittest.main()
