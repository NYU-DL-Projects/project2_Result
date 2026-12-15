"""Check which tokens and questions can contribute to T64 supervision."""
from pathlib import Path
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / "tools"), str(ARCHIVE / "project2_starterkit")]
import matched_warmup as warmup


class Encoding(dict):
    __getattr__ = dict.__getitem__


class CharacterTokenizer:
    eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        return [2, 3]

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def __call__(self, text, **kwargs):
        return Encoding(input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))])


class MatchedWarmupTests(unittest.TestCase):
    def test_one_line_variant_learns_marker_only_after_work(self):
        tok = CharacterTokenizer()
        row = dict(expression="18 * 24 - 7", answer="425")
        for example, trained in [(None, "425"), ({"line": "I will multiply"}, "\nFINAL: 425"),
                                 ({"line": "18 * 24 = 999"}, "=\nFINAL: 425")]:
            result = warmup.one_line_example(tok, row, example)["final"]
            self.assertEqual(result["labels"][-1], tok.eos_token_id)
            visible = "".join(chr(i) for i in result["labels"][:-1] if i != -100)
            self.assertEqual(visible, trained)

    def test_natural_work_preserves_all_lines_and_masks_intermediate_values(self):
        tok = CharacterTokenizer()
        row = dict(expression="18 * 24 - 7", answer="425")
        prefix = "18 * 24 = 999\n\nUse 999 next.\n999 - 7 = 22"
        seq = warmup.one_line_example(tok, row, {"line": "999 - 7 = 22", "working": prefix})["final"]
        self.assertEqual(seq["input_ids"][2:-1], tok.encode(prefix + "\nFINAL: 425"))
        trained = "".join(chr(token) for token in seq["labels"][:-1] if token != -100)
        self.assertEqual(trained, "=\n\n\n=\nFINAL: 425")

    def test_digit_weight_only_on_final_digits_and_normalized_per_question(self):
        import torch
        tok = CharacterTokenizer()
        rows = [dict(expression="18 * 24 - 17", answer="-425"), dict(expression="18 + 24", answer="42")]
        demo = {"line": "18 * 24 = 999"}
        batch_rows = [warmup.one_line_example(tok, r, demo, True) for r in rows]
        for r, ex in zip(rows, batch_rows):
            control = warmup.one_line_example(tok, r, demo)["final"]
            self.assertEqual(ex["final"]["input_ids"], control["input_ids"])
            self.assertEqual(ex["final"]["labels"], control["labels"])
        hard, easy = [ex["final"] for ex in batch_rows]
        self.assertEqual(hard["double_positions"], list(range(len(hard["labels"]) - 4, len(hard["labels"]) - 1)))
        self.assertNotIn("double_positions", easy)
        batch = warmup.collate(batch_rows, 0)
        mask = batch["labels"][:, 1:].ne(-100)
        weights = batch["token_weights"][:, 1:]
        self.assertFalse(weights[~mask].any())
        expected = (weights / weights.sum(1, keepdim=True))[mask]
        torch.testing.assert_close(warmup.loss_coefficients(batch, mask), expected)
        self.assertEqual(int((weights == 2).sum()), 3)
        self.assertEqual(float(weights[0].max()), 2)
        self.assertEqual(float(weights[1].max()), 1)
        for r, ex in zip(rows, batch_rows):
            no_work = warmup.one_line_example(tok, r, None, True)["final"]
            self.assertEqual(no_work.get("double_positions", []),
                             list(range(len(no_work["labels"]) - 4, len(no_work["labels"]) - 1))
                             if r == rows[0] else [])

    def test_double_eos_changes_only_terminal_coefficient_for_each_unpadded_sequence(self):
        import torch
        tok = CharacterTokenizer()
        rows = [dict(expression="18 * 24 - 17", answer="415"), dict(expression="8 - 9", answer="-1")]
        examples = [warmup.one_line_example(tok, row, demo, penalize_final_newline=True, length_band=True)
                    for row, demo in zip(rows, [{"line": "18 * 24 = 432"}, None])]
        batch = warmup.collate(examples, tok.eos_token_id)
        mask = batch["labels"][:, 1:].ne(-100)
        base = warmup.loss_coefficients(batch, mask)
        actual = warmup.loss_coefficients(batch, mask, double_final_eos=True)
        expected = base.clone()
        terminals = batch["labels"][:, 1:][mask].eq(tok.eos_token_id)
        self.assertEqual(int(terminals.sum()), len(rows))
        expected[terminals] *= 2
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_newline_sites_preserve_targets_and_end_before_the_first_answer_token(self):
        tok = CharacterTokenizer()
        for demo in (None, {"line": "Work: 18 * 24 = 999"}):
            row = dict(expression="18 * 24 - 17", answer="-425")
            ref = warmup.one_line_example(tok, row, demo)["final"]
            seq = warmup.one_line_example(tok, row, demo, penalize_final_newline=True)["final"]
            sites = seq.pop("newline_sites")
            self.assertEqual(seq, ref)
            after_colon = [chr(seq["input_ids"][pos]) for pos, suffix in sites if not suffix]
            self.assertEqual(after_colon, [":", " "])
            marker = (demo["line"] + "\n" if demo else "") + "FINAL:"
            start = seq["input_ids"].index(ord("F"))
            self.assertTrue(all(pos >= start - 1 for pos, _ in sites))
            self.assertEqual(sites[-1][0], 2 + len(marker))
            self.assertEqual(chr(seq["input_ids"][sites[-1][0] + 1]), "-")

    def test_boundary_penalty_handles_merged_tokens_and_leaves_other_sites_alone(self):
        import math
        import torch
        pieces = ["2", "\n", ":\n", ".\n", " \r\n", ": \n", "2\n", ": 1\n", "ordinary"]
        class Vocab:
            all_special_ids = []
            def get_vocab(self):
                return {piece: i for i, piece in enumerate(pieces)}
            def batch_decode(self, ids, **kwargs):
                return [pieces[t[0]] for t in ids]
        candidates = warmup.newline_candidates(Vocab(), ["FINAL:", ":", ""])
        self.assertEqual(candidates, {"": [1, 4], ":": [2, 5]})
        # Predictions at the end of working and after the first digit should have zero gradient.
        logits = torch.zeros((1, 4, len(pieces)), requires_grad=True)
        sites = {":": torch.tensor([[0, 1]]), "": torch.tensor([[0, 2]])}
        value = warmup.boundary_unlikelihood(logits, sites, {s:torch.tensor(v) for s,v in candidates.items()}, 1)
        self.assertAlmostEqual(value.item(), -2 * math.log(1 - 2 / len(pieces)), places=6)
        value.backward()
        self.assertTrue((logits.grad[0, [0, 3]] == 0).all())
        self.assertGreater(logits.grad[0, 1, 2].item(), 0)
        self.assertLess(logits.grad[0, 1, 1].item(), 0)
        self.assertGreater(logits.grad[0, 2, 1].item(), 0)

    def test_placement_sites_only_use_syntax_and_original_line_boundaries(self):
        tok = CharacterTokenizer()
        marker = tok.encode("FINAL:")
        prompt = [2, 3]
        def sites(work):
            return [(ids[len(prompt):-len(marker)+1], kind)
                    for ids, kind in warmup.placement_sites(tok, prompt, work, marker)]
        self.assertEqual(sites(""), [([], "start")])
        line = "1+2=999"
        self.assertEqual(sites(line), [([], "start")])
        self.assertEqual(sites("Note\n"+line), [([], "start"), (tok.encode("Note\n"), "before-equation")])
        four = "\n".join([line]*4)
        self.assertEqual(sites(four), [([], "start"), (tok.encode(four+"\n"), "budget")])
        self.assertEqual(sites("p"*71), [([], "start"), (tok.encode("p"*71+"\n"), "budget")])

    def test_late_gate_waits_for_syntax_and_preserves_early_sites(self):
        tok = CharacterTokenizer()
        marker = tok.encode("FINAL:")
        def sites(work, gate):
            return [(ids[1:1-len(marker)], kind) for ids, kind in
                    warmup.placement_sites(tok, [7], work, marker, require_equation=gate)]
        prose = "Note" + chr(10) + "p" * 71
        equation = "1+2=999"
        self.assertEqual(sites(prose, True), sites(prose, False)[:-1])
        delayed = prose + chr(10) + equation
        self.assertEqual(sites(delayed, True)[:-1], sites(prose, False)[:-1])
        self.assertEqual(sites(delayed, True)[-1], (tok.encode(delayed + chr(10)), "budget"))
        chain = "1*2=2+0=2"
        four = chain + chr(10) + chain
        self.assertEqual(sites(four, True), sites(four, False))
        self.assertEqual(sites(four, True)[-1][1], "budget")
        self.assertEqual(sites(prose + chr(10) + "12=12", True), sites(prose, True))

    def test_soft_late_placement_uses_one_site_per_stage(self):
        tok = CharacterTokenizer()
        marker = tok.encode("FINAL:")
        prose = "Note" + chr(10) + "p" * 71
        work = chr(10).join((prose, "more prose", "18*20=999", "1+2=3"))
        sites = warmup.placement_sites(tok, [7], work, marker, soft_gate=True)
        kinds = [kind for _, kind in sites]
        self.assertEqual(kinds, ["start", "before-equation", "budget-before-equation", "budget"])
        self.assertEqual(sites[2][0], [7] + tok.encode(prose + chr(10)) + marker[:-1])
        hard = warmup.placement_sites(tok, [7], work, marker, require_equation=True)
        self.assertEqual([site for site in sites if site[1] != "budget-before-equation"], hard)
        collated = warmup.collate_placement([sites], 0)
        self.assertEqual(collated["late"].tolist(), [False, False, True, True])
        self.assertEqual(collated["weights"].tolist(), [.5, .5, .5, 1.])
        four = chr(10).join(["1+2=3"] * 4)
        self.assertEqual(warmup.placement_sites(tok, [], four, marker, soft_gate=True),
                         warmup.placement_sites(tok, [], four, marker))

    def test_complete_marker_probability_changes_in_opposite_directions(self):
        import math
        import torch
        groups = [[([9, 1], "start"), ([9, 7, 1], "before-equation"), ([9, 8, 7, 1], "budget")]]
        batch = warmup.collate_placement(groups, 0)
        self.assertEqual(batch["weights"].tolist(), [.5, .5, 1])
        logits = torch.zeros(3, 4, 4, requires_grad=True)
        loss = warmup.placement_loss(logits, batch, torch.tensor([1, 2]), 1)
        self.assertAlmostEqual(loss.item(), -math.log(1-1/16)-math.log(1/16), places=5)
        loss.backward()
        for row, (a, b) in enumerate([(0, 1), (1, 2), (2, 3)]):
            sign = -1 if row==2 else 1
            self.assertGreater(sign*logits.grad[row,a,1].item(), 0)
            self.assertGreater(sign*logits.grad[row,b,2].item(), 0)
            self.assertTrue((logits.grad[row,[i for i in range(4) if i not in (a,b)]]==0).all())

    def test_doubled_late_weight_preserves_early_gradients(self):
        import torch
        groups = [[([9, 1], "start"), ([9, 7, 1], "before-equation"), ([9, 8, 7, 1], "budget")],
                  [([9, 1], "start")]]
        marker = torch.tensor([1, 2])
        rows = [{"final": {"input_ids": [9, 1], "labels": [-100, 1]}, "placement": group}
                for group in groups]
        logits = torch.zeros(4, 4, 4, requires_grad=True)
        gradients = []
        for multiplier in (1.0, 2.0):
            batch = warmup.collate(rows, 0, late_multiplier=multiplier)
            loss = warmup.placement_loss(logits, batch["placement"], marker, batch["question_count"])
            gradients.append(torch.autograd.grad(loss, logits)[0])
        early = [0, 1, 3]
        torch.testing.assert_close(gradients[1][early], gradients[0][early], rtol=0, atol=0)
        torch.testing.assert_close(gradients[1][2], 2 * gradients[0][2], rtol=0, atol=0)
        self.assertGreater(gradients[0][2].abs().sum().item(), 0)

    def test_length_band_cost_and_causal_eos_gradients(self):
        import torch
        lengths = torch.tensor([0, 7, 8, 9, 31, 32, 33, 128])
        self.assertEqual(warmup.length_cost(lengths).tolist(), [8, 1, 0, 0, 0, 0, 1, 96])
        # One uncertain EOS site per sequence, with every earlier site continuing.
        # The fourth row ends before the floor, so its surviving mass is censored at 5.
        logits = torch.zeros(4, 45, 2)
        logits[:, :, 1] = -60
        for i, offset in enumerate([4, 15, 34, 4]):
            logits[i, 2 + offset, 1] = 0
        logits.requires_grad_()
        spans = torch.tensor([[2, 8], [2, 20], [2, 35], [2, 4]])
        expected = (2.0 + 0.0 + 3.0 + 3.5) / 4
        loss = warmup.length_band_loss(logits, spans, 1)
        self.assertAlmostEqual(loss.item(), expected)
        # At 8–72 the long toy row no longer contributes, but both short rows still do.
        self.assertAlmostEqual(warmup.length_band_loss(logits, spans, 1, maximum=72).item(),
                               (2.0 + 3.5) / 4)
        self.assertEqual(warmup.length_cost(torch.tensor([7, 8, 32, 72, 73]), 72).tolist(),
                         [1, 0, 0, 0, 1])
        loss.backward()
        self.assertGreater(logits.grad[0, 6, 1].item(), 0)
        self.assertEqual(logits.grad[1, 17, 1].item(), 0)
        self.assertLess(logits.grad[2, 36, 1].item(), 0)
        self.assertTrue((logits.grad[:, :2] == 0).all())
        self.assertTrue((logits.grad[3, 7:] == 0).all())

    def test_length_band_preserves_final_newline_targets(self):
        tok = CharacterTokenizer()
        row = dict(expression="18 * 24 - 17", answer="415")
        anchors = []
        for demo in (None, {"line": "18 * 24 = 888"}):
            ref = warmup.one_line_example(tok, row, demo, penalize_final_newline=True)
            variant = warmup.one_line_example(tok, row, demo, penalize_final_newline=True, length_band=True)
            start, end = variant["final"]["response_span"]
            self.assertEqual((start, end), (1, len(ref["final"]["input_ids"]) - 3))
            anchors.append(variant)
            self.assertEqual({k: v for k, v in variant["final"].items() if k != "response_span"}, ref["final"])
        batch = warmup.collate(anchors, 0)
        self.assertEqual(batch["response_spans"].tolist(), [list(a["final"]["response_span"]) for a in anchors])

    def test_working_metric_requires_content_and_parseable_final(self):
        examples = [("=\nFINAL: 3", False), ("Working\nFINAL: 2", True),
                    ("2+2=7\nFINAL: 2", True), ("2+2=7", False)]
        records = [dict(text=t, metrics={"correct": c}, finished=True) for t, c in examples]
        metrics = warmup.format_summary(records, CharacterTokenizer())
        self.assertEqual((metrics["work_and_final"], metrics["equals_and_correct"]), (2, 1))

    def test_auxiliary_loss_only_sees_working_syntax(self):
        row = dict(expression="18 * 24 - 7", answer="425")
        text = "18 * 24 = 999\n999 - 7 = 425\nFINAL: 425"
        tok = CharacterTokenizer()
        control = warmup.training_example(tok, row)
        structured = warmup.training_example(tok, row, dict(text=text, linked=True))
        self.assertEqual(control["final"], structured["final"])
        self.assertEqual(structured["weight"], 0.5)
        labels = structured["working"]["labels"]
        self.assertEqual(labels[:2], [-100, -100])
        self.assertEqual(labels[-1], -100)
        visible = "".join(chr(label) for label in labels if label != -100)
        self.assertEqual(visible, " *  = \n -  = \n")
        self.assertEqual(structured["final"]["labels"][2:], tok.encode("FINAL: 425") + [tok.eos_token_id])

    def test_linked_and_correct_are_scored_independently(self):
        row = dict(expression="18 * 24 - 7", answer="425")
        linked_wrong = "18 * 24 = 101\n101 - 7 = 11\nFINAL: 11"
        counted = warmup.count_draws(row, linked_wrong)
        self.assertTrue(counted["linked"])
        self.assertFalse(counted["correct"])
        prose = warmup.count_draws(row, "Here is my work.\n" + linked_wrong)
        self.assertFalse(prose["linked"])
        self.assertTrue(prose["linked_with_prose"])
        self.assertFalse(warmup.count_draws(row, "FINAL: 425")["linked_correct"])
