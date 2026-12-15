"""Check T118's fixed set of lines on T117's two-digit chunks, its fill-in collection and its Level-2 filter."""

import ast
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ARCHIVE = Path(__file__).resolve().parents[1]
RESULT = ARCHIVE.parent / "result"
KIT = ARCHIVE / "project2_starterkit"
sys.path[:0] = [str(ARCHIVE / "tools"), str(KIT), str(Path(__file__).resolve().parent)]

import clean_trace_filter as ctf
import fill_in
import fill_in_chunks as fch
import fill_in_fixed_chunks as ffc
from group_recipes import FORMAT_BASES, FORMAT_PROBES, FORMAT_TASKS, SEED_PAIRED_TASKS, SOURCES, recipe
from group_workflow import format_tools, read_rows
from test_t117_fill_in_chunks import CASES as T117_CASES, FakeTokenizer, blanks, case

T61 = "12-06-01-23_C_sft-grpo-T61-fromT60-clean-lineage"
T61_CORPUS = RESULT / "configs" / T61 / "sft-examples.jsonl"

# The T117 branches in T118's form: the addition above the last two digits and the carry back are always written.
CASES = {
    "carry, no carry back": case("57 * 79 - 22", "4481",
        "57 * 70 = 3990\n57 * 9 = 513\n90 + 13 = 103\n39 + 5 + 1 = 45\n45 - 1 = 44\n100 - 22 = 78\n3 + 78 = 81\n"
        "44 + 0 = 44\n4400 + 81 = 4481\nFINAL: 4481"),
    "no carry, carry back": case("42 * 95 - 35", "3955",
        "42 * 90 = 3780\n42 * 5 = 210\n80 + 10 = 90\n37 + 2 + 0 = 39\n39 - 1 = 38\n100 - 35 = 65\n90 + 65 = 155\n"
        "38 + 1 = 39\n3900 + 55 = 3955\nFINAL: 3955"),
    "one-line product": case("31 * 60 - 33", "1827",
        "31 * 60 = 1860\n18 - 1 = 17\n100 - 33 = 67\n60 + 67 = 127\n17 + 1 = 18\n1800 + 27 = 1827\nFINAL: 1827"),
    "one-line product, no carry back": case("31 * 60 - 90", "1770",
        "31 * 60 = 1860\n18 - 1 = 17\n100 - 90 = 10\n60 + 10 = 70\n17 + 0 = 17\n1700 + 70 = 1770\nFINAL: 1770"),
    "ones product below 100": case("13 * 21 - 74", "199",
        "13 * 20 = 260\n13 * 1 = 13\n60 + 13 = 73\n2 + 0 + 0 = 2\n2 - 1 = 1\n100 - 74 = 26\n73 + 26 = 99\n1 + 0 = 1\n"
        "100 + 99 = 199\nFINAL: 199"),
    "small ones product with a carry": case("13 * 24 - 50", "262",
        "13 * 20 = 260\n13 * 4 = 52\n60 + 52 = 112\n2 + 0 + 1 = 3\n3 - 1 = 2\n100 - 50 = 50\n12 + 50 = 62\n2 + 0 = 2\n"
        "200 + 62 = 262\nFINAL: 262"),
    "hundreds 0 after the borrow": case("11 * 13 - 50", "93",
        "11 * 10 = 110\n11 * 3 = 33\n10 + 33 = 43\n1 + 0 + 0 = 1\n1 - 1 = 0\n100 - 50 = 50\n43 + 50 = 93\n0 + 0 = 0\n"
        "FINAL: 93"),
    "hundreds 0, then a carry back": case("11 * 17 - 15", "172",
        "11 * 10 = 110\n11 * 7 = 77\n10 + 77 = 87\n1 + 0 + 0 = 1\n1 - 1 = 0\n100 - 15 = 85\n87 + 85 = 172\n0 + 1 = 1\n"
        "100 + 72 = 172\nFINAL: 172"),
    "last two digits 00": case("42 * 95 - 90", "3900",
        "42 * 90 = 3780\n42 * 5 = 210\n80 + 10 = 90\n37 + 2 + 0 = 39\n39 - 1 = 38\n100 - 90 = 10\n90 + 10 = 100\n"
        "38 + 1 = 39\n3900 + 0 = 3900\nFINAL: 3900"),
}


class FixedChunks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(KIT / "train.csv")
        cls.parent = fill_in.load_parent(T61_CORPUS)

    def test_module_computes_nothing_and_is_registered(self):
        tree = ast.parse(inspect.getsource(ffc))
        for node in ast.walk(tree):
            self.assertFalse(isinstance(node, (ast.BinOp, ast.AugAssign, ast.UnaryOp)), ast.dump(node)[:80])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {"eval", "exec", "int", "sum", "divmod", "pow", "abs", "round", "max",
                                                "min", "float", "ord"})
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imported |= {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
        self.assertFalse(imported & {"partial_product_traces", "split_subtraction"})  # Level-3 verifiers.
        self.assertEqual((FORMAT_TASKS["T118"], FORMAT_PROBES["Q28"]), ("fill_in_fixed_chunks", "T118"))
        self.assertEqual((SOURCES["T118"], SOURCES["Q28"]), (("T61",), ("T61",)))
        self.assertEqual(FORMAT_BASES["fill_in_fixed_chunks"], ("fill_in_chunks",))
        self.assertEqual(format_tools("fill_in_fixed_chunks"),
                         ("clean_trace_filter.py", "fill_in.py", "fill_in_chunks.py", "fill_in_fixed_chunks.py"))
        # T61's recipe with T117 sft3's three SFT epochs; nothing else differs.
        self.assertEqual(recipe("T118").sft_epochs, 3)
        self.assertEqual(recipe("T118", {"sft_epochs": 1}), recipe("T61"))
        self.assertIn("T118", SEED_PAIRED_TASKS)
        self.assertEqual((ffc.STRICT_BLANKS, ffc.MAX_BLANKS, ffc.MAX_TARGET_TOKENS), (True, 8, 128))

    def test_every_branch_is_accepted_with_its_label_and_rejected_without(self):
        for name, (row, text) in CASES.items():
            with self.subTest(name):
                self.assertTrue(ffc.accepted(row, text))
                self.assertTrue(ffc.fixed_chunk_shape(row["expression"], text))  # Reads no label.
                self.assertFalse(ffc.accepted({**row, "answer": row["answer"] + "1"}, text))
                # With a carry back and a one-line product both formats write every line; elsewhere they differ.
                self.assertEqual(fch.accepted(row, text), name == "one-line product")

    def test_t117_traces_are_not_t118_traces_and_t117_is_unchanged(self):
        for name, (row, text) in T117_CASES.items():
            with self.subTest(name):
                self.assertTrue(fch.accepted(row, text))
                if name == "one-line product":  # The only branch where both write every line: a carry back exists.
                    self.assertTrue(ffc.accepted(row, text))
                else:
                    self.assertFalse(ffc.accepted(row, text))

    def test_a_carry_must_be_read_not_chosen(self):
        row, text = CASES["no carry, carry back"]
        for old, new in (("37 + 2 + 0 = 39", "37 + 2 + 1 = 40"),   # T117 sft3's error: a carry that is not there.
                         ("37 + 2 + 0 = 39", "37 + 2 = 39"),       # The carry term left out.
                         ("38 + 1 = 39\n", ""),                    # The carry back left out.
                         ("38 + 1 = 39", "38 + 0 = 38")):          # 155 has a hundreds digit.
            with self.subTest(new):
                bad = text.replace(old, new)
                self.assertFalse(ffc.fixed_chunk_shape(row["expression"], bad))
        row, text = CASES["carry, no carry back"]
        for old, new in (("44 + 0 = 44\n", ""), ("44 + 0 = 44", "44 + 1 = 45"), ("44 + 0 = 44", "44 + 00 = 44")):
            with self.subTest(new):
                self.assertFalse(ffc.fixed_chunk_shape(row["expression"], text.replace(old, new)))
        # A carry back cannot leave the hundreds at 0 and skip the reassembly (the review's counterexample).
        row, text = CASES["one-line product"]
        bad = text.replace("17 + 1 = 18\n1800 + 27 = 1827\nFINAL: 1827", "17 + 1 = 0\nFINAL: 27")
        self.assertFalse(ffc.fixed_chunk_shape(row["expression"], bad))
        self.assertTrue(text != bad and ffc.fixed_chunk_shape(row["expression"], text))

    def test_each_inserted_number_is_its_field(self):
        """Walk every T61 multiply-subtract opening with and without carries; check every inserted head."""
        checked = 0
        for key, draft in self.parent.items():
            row = next(r for r in self.rows if r["id"] == key)
            if not ctf.HARD.fullmatch(row["expression"]):
                continue
            expression, c = row["expression"], row["expression"].split(" - ")[1]
            prefix = ffc.opening(expression, draft)
            self.assertIsNotNone(prefix, key)
            products = [line.rsplit(" = ", 1)[1] for line in prefix.split("\n")[:-1]]
            for carry in (False, True):
                p, values = prefix, []
                if len(products) == 2:
                    low_sum = "150" if carry else "50"
                    values.append(low_sum)
                    p = ffc.next_prefix(expression, p, values)
                    highs = [product[:-2] or "0" for product in products] + ["1" if carry else "0"]
                    self.assertEqual(p.split("\n")[-1], " + ".join(highs) + " = ")
                    values.append("45")
                    p = ffc.next_prefix(expression, p, values)
                    high, low = "45", "50"
                else:
                    (product,) = products
                    high, low = product[:-2], product[-2:].lstrip("0") or "0"
                self.assertEqual(p.split("\n")[-1], f"{high} - 1 = ")
                for value, head in (("44", f"100 - {c} = "), ("78", f"{low} + 78 = ")):
                    values.append(value)
                    p = ffc.next_prefix(expression, p, values)
                    self.assertEqual(p.split("\n")[-1], head)
                back = "128" if carry else "81"
                values.append(back)
                p = ffc.next_prefix(expression, p, values)
                self.assertEqual(p.split("\n")[-1], "44 + 1 = " if carry else "44 + 0 = ")
                top = "45" if carry else "44"
                values.append(top)
                p = ffc.next_prefix(expression, p, values)
                self.assertEqual(p.split("\n")[-1], f"{top}00 + {back[-2:].lstrip('0') or '0'} = ")
                values.append(top + back[-2:])
                p = ffc.next_prefix(expression, p, values)
                self.assertEqual(p.split("\n")[-1], "FINAL: ")
            checked += 1
        self.assertEqual(checked, 277)  # Every T61 multiply-subtract trace yields an opening.

    def test_fill_in_follows_every_branch_in_one_batch(self):
        rows, scripts, expected = [], [], []
        for name, (row, text) in CASES.items():
            kept = 1 if name.startswith("one-line product") else 2
            rows.append(row)
            scripts.append(("\n".join(text.split("\n")[:kept]) + "\nX\nFINAL: 0", blanks(text, kept)))
            expected.append(text)
        rounds = [[(draft, True) for draft, _ in scripts]]
        active, step = list(range(len(rows))), 0
        while active:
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
            candidates = ffc.fill_in(None, FakeTokenizer(), rows, 0.0)
        self.assertEqual([c["completion"] for c in candidates], expected)
        self.assertTrue(all(ffc.accepted(row, c["completion"]) for row, c in zip(rows, candidates)))


if __name__ == "__main__":
    unittest.main()
