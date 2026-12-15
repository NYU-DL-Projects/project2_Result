"""Check T56's format, masking, and training-only evidence without running a model."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE / 'tools'), str(ARCHIVE / 'project2_starterkit')]
from group_recipes import prompt_for, recipe, training_pool
from group_workflow import read_rows, split_rows
from standard_trace import PARENT, SAMPLES, demonstrations, masked_example, select_stage, strict_trace, training_reward


class T56Tests(unittest.TestCase):
    def test_syntax_and_final_are_independent(self):
        self.assertEqual(training_reward('2 + 3 = 999\nFINAL: 5', 5), 1)
        self.assertEqual(training_reward('2 + 3 = 999\nFINAL: 7', 5), .1)
        self.assertEqual(training_reward('2 + 3 = 2 + 3 = 5\nFINAL: 5', 5), .9)
        self.assertEqual(training_reward('2 + 3 = 5 FINAL: 5', 5), 0)
        self.assertFalse(strict_trace('FINAL: 5'))
        self.assertFalse(strict_trace('2 + 3 = 5\nExtra explanation\nFINAL: 5'))

    def test_mask_signed_numbers_but_preserve_binary_minus(self):
        class CharacterTokenizer:
            eos_token_id = 0
            def apply_chat_template(self, messages, **kwargs):
                return [1, 2]
            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=list(map(ord, text)),
                                       offset_mapping=[(i, i+1) for i in range(len(text))])
        example = masked_example(CharacterTokenizer(), '-10 - -2', '-10 - -2 = -8\nFINAL: -8')
        labels = example['labels']
        self.assertEqual(labels[:2], [-100,-100])
        self.assertEqual(''.join(chr(t) for t in labels[2:-1] if t != -100), ' -  = \nFINAL: -8')
        self.assertEqual(labels[-1], 0)

    def test_panel_and_source_match(self):
        kit = ARCHIVE / 'project2_starterkit'
        rows = read_rows(kit / 'train.csv')
        ids = set(training_pool(rows, 'standard'))
        self.assertTrue(ids.isdisjoint(r['id'] for r in split_rows(kit, 'holdout')))
        raw = (ARCHIVE.parent / 'result/evaluations/train' / PARENT / 'completions.jsonl').read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), SAMPLES)
        selected, counts = demonstrations(raw,{r['id']:r for r in rows if r['id'] in ids})
        self.assertEqual(len({r['id'] for r in selected}),421)
        self.assertEqual(counts['DD * DD - DD'],67)
        self.assertEqual(counts['DD + D * D'],1)
        self.assertEqual(recipe('T56').trainable_count,549888)
        prompt = prompt_for('11 * 23 - 17', recipe('T56').prompt)[0]['content']
        self.assertIn('Calculate 11 * 23 - 17.', prompt)
        self.assertTrue(prompt.endswith('then add the partial products.'))

    def test_select_step(self):
        def counts(correct,strict,joint):
            return {'all':{'correct':correct}, 'trace':{'strict':strict,'joint':joint}}
        candidates={'a':counts(285,269,260),'b':counts(280,280,260),'c':counts(283,270,255)}
        self.assertEqual(select_stage(candidates),'c')
        self.assertEqual(select_stage({'a':counts(282,255,247),'b':counts(281,257,251)}),'b')


if __name__ == '__main__':
    unittest.main()
