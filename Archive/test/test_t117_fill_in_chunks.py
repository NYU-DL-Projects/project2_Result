"""Check T117's two-digit-chunk format, its fill-in collection and its Level-2 filter, without a model."""

import ast
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
RESULT = ARCHIVE.parent / "result"
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT)]

import clean_trace_filter as ctf
import fill_in
import fill_in_chunks as fch
import fill_in_complement as fic
from group_recipes import FORMAT_PROBES, FORMAT_TASKS, SEED_PAIRED_TASKS, SOURCES, recipe
from group_workflow import read_rows

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T61_CORPUS = RESULT / "configs" / T61 / "sft-examples.jsonl"
DRAFT = "57 * 70 = 3990\n57 * 9 = 513\n3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481"


def case(expression, answer, text):
    return {"expression": expression, "answer": answer}, text


# One trace per branch of the format.
CASES = {
    "carry, no carry back": case("57 * 79 - 22", "4481",
        "57 * 70 = 3990\n57 * 9 = 513\n90 + 13 = 103\n39 + 5 + 1 = 45\n45 - 1 = 44\n100 - 22 = 78\n3 + 78 = 81\n"
        "4400 + 81 = 4481\nFINAL: 4481"),
    "no carry, carry back": case("42 * 95 - 35", "3955",
        "42 * 90 = 3780\n42 * 5 = 210\n80 + 10 = 90\n37 + 2 = 39\n39 - 1 = 38\n100 - 35 = 65\n90 + 65 = 155\n"
        "38 + 1 = 39\n3900 + 55 = 3955\nFINAL: 3955"),
    "one-line product": case("31 * 60 - 33", "1827",
        "31 * 60 = 1860\n18 - 1 = 17\n100 - 33 = 67\n60 + 67 = 127\n17 + 1 = 18\n1800 + 27 = 1827\nFINAL: 1827"),
    "one hundreds term": case("13 * 21 - 74", "199",
        "13 * 20 = 260\n13 * 1 = 13\n60 + 13 = 73\n2 - 1 = 1\n100 - 74 = 26\n73 + 26 = 99\n100 + 99 = 199\nFINAL: 199"),
    "small ones product with a carry": case("13 * 24 - 50", "262",
        "13 * 20 = 260\n13 * 4 = 52\n60 + 52 = 112\n2 + 1 = 3\n3 - 1 = 2\n100 - 50 = 50\n12 + 50 = 62\n200 + 62 = 262\n"
        "FINAL: 262"),
    "hundreds 0 after the borrow": case("11 * 13 - 50", "93",
        "11 * 10 = 110\n11 * 3 = 33\n10 + 33 = 43\n1 - 1 = 0\n100 - 50 = 50\n43 + 50 = 93\nFINAL: 93"),
    "hundreds 0, then a carry back": case("11 * 17 - 15", "172",
        "11 * 10 = 110\n11 * 7 = 77\n10 + 77 = 87\n1 - 1 = 0\n100 - 15 = 85\n87 + 85 = 172\n0 + 1 = 1\n100 + 72 = 172\n"
        "FINAL: 172"),
    "last two digits 00": case("42 * 95 - 90", "3900",
        "42 * 90 = 3780\n42 * 5 = 210\n80 + 10 = 90\n37 + 2 = 39\n39 - 1 = 38\n100 - 90 = 10\n90 + 10 = 100\n"
        "38 + 1 = 39\n3900 + 0 = 3900\nFINAL: 3900"),
}
ROW, TRACE = CASES["carry, no carry back"]


def blanks(text, kept):
    """The values the model filled, in order, from a finished trace."""
    lines = text.split("\n")[kept:]
    return [line.rsplit(" = ", 1)[1] if " = " in line else line[len("FINAL: "):] for line in lines]


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "<chat>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text)}  # One token per character, enough to test the budget check.


class FillInChunks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")
        cls.parent = fill_in.load_parent(T61_CORPUS)

    def test_modules_compute_no_intermediate_values(self):
        for module in (fill_in, fch):
            tree = ast.parse(inspect.getsource(module))
            for node in ast.walk(tree):
                if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(
                        node.op, (ast.Mult, ast.Sub, ast.Pow, ast.FloorDiv, ast.Mod, ast.MatMult)):
                    self.fail(f"{module.__name__}: arithmetic {type(node.op).__name__} at line {node.lineno}")
                if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Div):  # Path joins only.
                    right = node.right if isinstance(node, ast.BinOp) else node.value
                    self.assertTrue((isinstance(right, ast.Constant) and isinstance(right.value, str))
                                    or (isinstance(right, ast.Name) and right.id in {"CORPUS_FILE", "source_id", "run"}),  # Run IDs.
                                    f"{module.__name__}: / at line {node.lineno}")
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):  # Slice bounds such as [-2:].
                    self.assertIsInstance(node.operand, ast.Constant)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {"eval", "exec", "sum", "divmod", "pow", "abs", "round", "max", "min",
                                                    "float", "ord"}, f"{module.__name__} line {node.lineno}")
                    if node.func.id == "int":  # Only the supplied label and Counter totals are read as numbers.
                        (arg,) = node.args
                        self.assertIn(ast.unparse(arg), {"row['answer']", "counts[key]"},
                                      f"{module.__name__}: int() at line {node.lineno}")
            imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            imported |= {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
            self.assertFalse(imported & {"partial_product_traces", "split_subtraction"})  # Level-3 verifiers.
        self.assertEqual((FORMAT_TASKS["T117"], FORMAT_PROBES["Q27"]), ("fill_in_chunks", "T117"))
        self.assertEqual((SOURCES["T117"], SOURCES["Q27"]), (("T61",), ("T61",)))
        self.assertEqual(recipe("T117"), recipe("T61"))
        self.assertIn("T117", SEED_PAIRED_TASKS)
        self.assertEqual((fch.STRICT_BLANKS, fch.MAX_BLANKS, fch.MAX_TARGET_TOKENS), (True, 8, 128))

    def test_every_branch_is_accepted_with_its_label_and_rejected_without(self):
        for name, (row, text) in CASES.items():
            with self.subTest(name):
                self.assertTrue(fch.accepted(row, text))
                self.assertTrue(fch.chunk_shape(row["expression"], text))  # Reads no label.
                self.assertFalse(fch.accepted({**row, "answer": row["answer"] + "1"}, text))

    def test_written_forms_copies_and_reassembly(self):
        rejected = {
            "dropped carry": ("39 + 5 + 1", "39 + 5"),
            "not the hundreds of 513": ("39 + 5 + 1", "39 + 6 + 1"),
            "carry from a wide sum": ("90 + 13 = 103\n39 + 5 + 1", "90 + 13 = 9903\n39 + 5 + 99"),
            "leading zero in a carry": ("3 + 78 = 81\n", "3 + 78 = 081\n44 + 0 = 44\n"),
            "leading zero in the borrow": ("45 - 1 = 44\n100 - 22 = 78\n3 + 78 = 81\n4400", "45 - 1 = 044\n100 - 22 = 78\n3 + 78 = 81\n04400"),
            "wide complement": ("100 - 22 = 78\n3 + 78", "100 - 22 = 12345678\n3 + 12345678"),
            "low chunk with a leading zero": ("3 + 78", "03 + 78"),
            "reassembly drops the low chunk": ("3 + 78 = 81\n4400 + 81", "3 + 78 = 82\n4400 + 82"),
            "reassembly drops the hundreds": ("45 - 1 = 44\n100 - 22 = 78\n3 + 78 = 81\n4400 + 81", "45 - 1 = 43\n100 - 22 = 78\n3 + 78 = 81\n4300 + 81"),
            "wrong borrow constant": ("45 - 1 = 44", "45 - 2 = 43"),
            "not the subtrahend": ("100 - 22", "100 - 23"),
            "not the surface split of 79": ("57 * 9 = 513", "57 * 8 = 456"),
            "product with a leading zero": ("57 * 9 = 513", "57 * 9 = 0513"),
            "unbalanced parenthesis": ("57 * 70 = 3990", "(57 * 70 = 3990"),
            "no spaces": ("57 * 9 = 513", "57*9=513"),
        }
        for name, (old, new) in rejected.items():
            with self.subTest(name):
                self.assertIn(old, TRACE)
                self.assertFalse(fch.accepted(ROW, TRACE.replace(old, new)))
        self.assertFalse(fch.accepted(ROW, TRACE.replace("4400 + 81 = 4481\n", "")))
        self.assertFalse(fch.accepted(ROW, TRACE + "\nFINAL: 4481"))
        self.assertFalse(fch.accepted(ROW, DRAFT))
        row, tiny = CASES["hundreds 0 after the borrow"]
        self.assertFalse(fch.accepted(row, tiny.replace("1 - 1 = 0", "1 - 1 = 00").replace("FINAL: 93", "0000 + 93 = 93\nFINAL: 93")))
        self.assertFalse(fch.accepted({**row, "answer": "9"}, tiny.replace("43 + 50 = 93\nFINAL: 93", "43 + 50 = 09\nFINAL: 9")))
        # A wrong product below 100 has no hundreds: the format inserts nothing in their place.
        made_up = "11 * 10 = 10\n11 * 3 = 33\n10 + 33 = 43\n0 - 1 = 0\n100 - 50 = 50\n43 + 50 = 93\nFINAL: 93"
        self.assertFalse(fch.accepted(row, made_up))
        self.assertIsNone(fch.opening(row["expression"], "11 * 10 = 10\n11 * 3 = 33\n10 + 33 = 43\nFINAL: 43"))
        self.assertIsNone(fch.opening("31 * 60 - 33", "31 * 60 = 60\n60 - 33 = 27\nFINAL: 27"))
        for wrong_zero in ("31 * 0 = 0\n31 * 60 = 1860", "31 * -0 = 0\n31 * 60 = 1860"):
            self.assertIsNone(fch.opening("31 * 60 - 33", wrong_zero + "\nFINAL: 1827"))
        # T61 sometimes adds `28 * 0 = 0` after a one-line product (train_0161); only the product line is kept, and a
        # finished trace that still contains the extra line fails the filter.
        self.assertEqual(fch.opening("31 * 60 - 33", "31 * 60 = 1860\n31 * 0 = 0\nFINAL: 1827"), "31 * 60 = 1860\n18 - 1 = ")
        _, short = CASES["one-line product"]
        self.assertFalse(fch.accepted({"expression": "31 * 60 - 33", "answer": "1827"},
                                      short.replace("1860\n", "1860\n31 * 0 = 0\n", 1)))
        for unicode_digits in (("90 + 13 = 103\n", "90 + 13 = 1٠٣\n"), ("39 + 5 + 1 = 45\n45", "39 + 5 + 1 = 4５\n4５"),
                               ("57 * 70", "57 * 7０")):
            self.assertFalse(fch.accepted(ROW, TRACE.replace(*unicode_digits)))
        for product in (("57 * 9 = 513\n90 + 13 = 103\n39 + 5 + 1", "57 * 9 = 10513\n90 + 13 = 103\n39 + 105 + 1"),
                        ("57 * 70 = 3990", "57 * 70 = 9999999990"), ("57 * 9 = 513", "57 * 9 = 0")):
            self.assertFalse(fch.accepted(ROW, TRACE.replace(*product)))
        complement = DRAFT.replace("4503 - 22 = 4481", "4503 - 100 = 4403\n100 - 22 = 78\n4403 + 78 = 4481")
        self.assertTrue(fic.accepted(ROW, complement) and not fch.accepted(ROW, complement))  # Formats differ.
        # Two errors that cancel, with consistent copies, pass: only the written form and the label are checked.
        self.assertTrue(fch.accepted(ROW, TRACE.replace("100 - 22 = 78\n3 + 78", "100 - 22 = 88\n3 + 88")))
        self.assertFalse(fch.chunk_shape("7 + 8", "7 + 8 = 15\nFINAL: 15"))  # Other templates: no shape, no crash.
        for junk in ("", "\n\n", "FINAL: -5", "57 * 70 = -3990\n57 * 9 = 513", "90 + 13 = \nFINAL: 4481"):
            self.assertFalse(fch.chunk_shape(ROW["expression"], junk))

    def test_a_factor_used_twice_still_marks_the_tens_product(self):
        """`30 * 34` splits into `30 * 30` and `30 * 4` (train_1112, train_1201, validation_0097 have this form)."""
        row = {"expression": "30 * 34 - 10", "answer": "1010"}
        good = ("30 * 30 = 900\n30 * 4 = 120\n0 + 20 = 20\n9 + 1 = 10\n10 - 1 = 9\n100 - 10 = 90\n20 + 90 = 110\n"
                "9 + 1 = 10\n1000 + 10 = 1010\nFINAL: 1010")
        self.assertTrue(fch.accepted(row, good))
        swapped = good.replace("30 * 30 = 900\n30 * 4 = 120\n0 + 20 = 20\n9 + 1", "30 * 4 = 120\n30 * 30 = 900\n20 + 0 = 20\n1 + 9")
        self.assertTrue(fch.accepted(row, swapped))
        narrow_tens = ("30 * 30 = 50\n30 * 4 = 120\n50 + 20 = 20\n1 - 1 = 9\n100 - 10 = 90\n20 + 90 = 110\n9 + 1 = 10\n"
                       "1000 + 10 = 1010\nFINAL: 1010")
        self.assertFalse(fch.accepted(row, narrow_tens))
        self.assertIsNone(fch.opening(row["expression"], "30 * 30 = 50\n30 * 4 = 120\n50 + 120 = 170"))
        self.assertIsNone(fch.next_prefix("7 + 8", "7 + 8 = ", ["15"]))  # Other templates and broken prefixes: None.
        self.assertIsNone(fch.next_prefix(row["expression"], "garbage\n1 - 1 = ", ["0"]))

    def test_collection_and_filter_read_openings_alike(self):
        variants = {"x sign": TRACE.replace("57 * 70", "57 × 70"), "blank line": TRACE.replace("3990\n", "3990\n\n", 1),
                    "padded lines": TRACE.replace("\n", "  \n")}
        for name, text in variants.items():
            with self.subTest(name):
                self.assertTrue(fch.accepted(ROW, text))
                self.assertEqual(fch.opening(ROW["expression"], text), "57 * 70 = 3990\n57 * 9 = 513\n90 + 13 = ")
        self.assertIsNotNone(fch.opening(ROW["expression"], "57 * 70 = 3990\n57 * 9 = 513"))  # Ends after the products.

    def test_each_inserted_number_is_its_field(self):
        """Walk every T61 multiply-subtract opening with values that take each branch; check every inserted head."""
        checked = 0
        for key, draft in self.parent.items():
            row = next(r for r in self.rows if r["id"] == key)
            if not ctf.HARD.fullmatch(row["expression"]):
                continue
            expression, c = row["expression"], row["expression"].split(" - ")[1]
            prefix = fch.opening(expression, draft)
            self.assertIsNotNone(prefix, key)
            lines = prefix.split("\n")[:-1]
            products = [line.rsplit(" = ", 1)[1] for line in lines]
            for carry in (False, True):
                p = prefix
                if len(products) == 2:
                    (p1, p2) = products
                    lows = [p1[-2:].lstrip("0") or "0", p2[-2:].lstrip("0") or "0"]
                    self.assertEqual(p.split("\n")[-1], f"{lows[0]} + {lows[1]} = ")
                    low_sum = "150" if carry else "50"
                    highs = [h for h in (p1[:-2], p2[:-2], low_sum[:-2]) if h]
                    values = [low_sum]
                    p = fch.next_prefix(expression, p, values)
                    if len(highs) > 1:
                        self.assertEqual(p.split("\n")[-1], " + ".join(highs) + " = ")
                        values.append("45")
                        p = fch.next_prefix(expression, p, values)
                        high = "45"
                    else:
                        high = highs[0]
                    low = low_sum[-2:].lstrip("0") or "0"
                else:
                    (product,) = products
                    values, high, low = [], product[:-2], product[-2:].lstrip("0") or "0"
                self.assertEqual(p.split("\n")[-1], f"{high} - 1 = ")
                for value, head in (("44", f"100 - {c} = "), ("78", f"{low} + 78 = ")):
                    values.append(value)
                    p = fch.next_prefix(expression, p, values)
                    self.assertEqual(p.split("\n")[-1], head)
                back = "128" if carry else "81"
                values.append(back)
                p = fch.next_prefix(expression, p, values)
                if carry:
                    self.assertEqual(p.split("\n")[-1], "44 + 1 = ")
                    values.append("45")
                    p = fch.next_prefix(expression, p, values)
                top = "45" if carry else "44"
                self.assertEqual(p.split("\n")[-1], f"{top}00 + {back[-2:].lstrip('0') or '0'} = ")
                values.append(top + back[-2:])
                p = fch.next_prefix(expression, p, values)
                self.assertEqual(p.split("\n")[-1], "FINAL: ")
                self.assertIsNone(fch.next_prefix(expression, p, [*values, top + back[-2:]]))  # Nothing after FINAL.
            checked += 1
        self.assertEqual(checked, 277)  # Every T61 multiply-subtract trace yields an opening.

    def test_fill_in_follows_every_branch_in_one_batch(self):
        rows, scripts, expected = [], [], []
        for name, (row, text) in CASES.items():
            kept = 1 if name == "one-line product" else 2
            rows.append(row)
            scripts.append(("\n".join(text.split("\n")[:kept]) + "\nX\nFINAL: 0", blanks(text, kept)))
            expected.append(text)
        rounds = [[(draft, True) for draft, _ in scripts]]
        active = list(range(len(rows)))
        step = 0
        while active:  # The engine asks only the still open candidates, in order; their blank counts differ.
            replies, still = [], []
            for i in active:
                values = scripts[i][1]
                last = step + 1 == len(values)
                replies.append((values[step] + ("" if last else "\n"), last))
                if not last:
                    still.append(i)
            rounds.append(replies)
            active, step = still, step + 1
        script = iter(rounds)
        with patch.object(fill_in, "_generate", lambda *args: next(script)):
            candidates = fch.fill_in(None, FakeTokenizer(), rows, 0.0)
        self.assertEqual([c["completion"] for c in candidates], expected)

    def test_fill_in_drops_unfinished_and_malformed_blanks(self):
        for reply in ("103", "103 then\n", "0103\n", "9903\n", "1٠٣\n"):  # No line break, text, written form, digits.
            script = iter([[(DRAFT, True)], [(reply, False)]])
            with self.subTest(reply), patch.object(fill_in, "_generate", lambda *args: next(script)):
                (candidate,) = fch.fill_in(None, FakeTokenizer(), [ROW], 0.0)
                self.assertIsNone(candidate["completion"])
        values = blanks(TRACE, 2)
        for first in ("103\n", "103 \n", "103\r\n"):  # The same valid value ending at a line break continues.
            script = iter([[(DRAFT, True)], [(first, False)], *[[(v + "\n", False)] for v in values[1:-1]], [(values[-1], True)]])
            with self.subTest(repr(first)), patch.object(fill_in, "_generate", lambda *args: next(script)):
                (candidate,) = fch.fill_in(None, FakeTokenizer(), [ROW], 0.0)
                self.assertEqual(candidate["completion"], TRACE)
        script = iter([[(DRAFT, True)], *[[(v + "\n", False)] for v in values[:-1]], [(values[-1], False)]])
        with patch.object(fill_in, "_generate", lambda *args: next(script)):
            (unfinished,) = fch.fill_in(None, FakeTokenizer(), [ROW], 0.0)
        self.assertIsNone(unfinished["completion"])  # The final answer must end the reply.
        self.assertEqual(fill_in.blank("3890", strict=False), "3890")  # T65 and T116 keep their collection rule.
        self.assertIsNone(fill_in.blank("3890", strict=True))

    def test_token_budget(self):
        self.assertEqual(fill_in.target_tokens(FakeTokenizer(), "abc"), 4)  # The end-of-turn token is counted.
        self.assertEqual(fch.MAX_TARGET_TOKENS, 128)
        self.assertEqual([fill_in.keep(fch, ROW, TRACE, n) for n in (127, 128, 129)], [True, True, False])
        self.assertTrue(fill_in.keep(fic, ROW, DRAFT.replace("4503 - 22 = 4481", "4503 - 100 = 4403\n100 - 22 = 78\n"
                                                                  "4403 + 78 = 4481"), 500))  # No budget for T116.
        self.assertFalse(fill_in.keep(fch, ROW, None, None))

    def test_corpus_and_adoption(self):
        row = next(r for r in self.rows if r["expression"] == "42 * 95 - 35")
        _, carry = CASES["no carry, carry back"]
        examples = fill_in.build_corpus(fch, self.rows, self.parent, {row["id"]: {"completion": carry, "round": 1}}, 42)
        self.assertEqual(len(examples), 1501)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / fch.CORPUS_FILE
            path.write_text("".join(json.dumps(e) + "\n" for e in examples))
            self.assertEqual(fch.load_examples(self.rows, path)[1]["by_template"]["DD * DD - DD"], 1)
            other = next(r for r in self.rows if r["expression"] == "31 * 60 - 33")
            traces = Path(tmp) / "predictions.jsonl"
            traces.write_text("".join(json.dumps(item) + "\n" for item in (
                {"id": row["id"], "completion": "  " + carry.replace("\n", " \n\n"), "finished": True},
                {"id": other["id"], "completion": "31 * 60 = 1860\n18 - 1 = 17\n100 - 33", "finished": False})))
            self.assertEqual(fch.adoption(self.rows, traces),
                             {"DD * DD - DD": {"questions": 2, "chunk_shape": 1, "unfinished": 1}})


if __name__ == "__main__":
    unittest.main()
