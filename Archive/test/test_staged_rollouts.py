from pathlib import Path
import sys
import unittest

archive = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(archive / 'tools'), str(archive / 'project2_starterkit')]
from staged_rollouts import STAGES, LIMITS, collection_gate, conversation


class StagedCollectionTests(unittest.TestCase):
    def test_staged_replies_are_verbatim_and_in_order(self):
        expression = '20 * 31 - 14'
        replies = ['  self-written\ntext', 'raw second turn', 'raw sum']
        chat = conversation(expression, replies, 'staged')
        self.assertEqual([m['content'] for m in chat if m['role'] == 'assistant'], replies)
        self.assertIn(expression, chat[0]['content'])
        self.assertEqual([m['content'] for m in chat[2::2]], list(STAGES[1:]))
        self.assertEqual(sum(LIMITS), 128)
        all_at_once, = conversation(expression, [], 'onepass')
        for instruction in STAGES:
            self.assertIn(instruction, all_at_once['content'])
            self.assertFalse(any(c.isdigit() for c in instruction))

    def test_gate_counts_expressions_once_across_arms(self):
        samples = {'onepass': {'distinct_joint': list(range(20))},
                   'staged': {'distinct_joint': list(range(10, 29))}}
        self.assertFalse(collection_gate(samples)['passed'])
        samples['staged']['distinct_joint'].extend([29, 29])
        gate = collection_gate(samples)
        self.assertEqual((gate['distinct'], gate['overlap'], gate['passed']), (30, 10, True))
