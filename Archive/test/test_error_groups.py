import json
from collections import Counter
from pathlib import Path
import sys
import unittest
a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a/'tools'), str(a/'project2_starterkit')]
import error_groups as e


class ErrorGroupsTests(unittest.TestCase):
    def test_reward_gate_and_cap(self):
        q = "23 * 45 - 12"
        incoming = [0.2, 1.1, 0.1]
        self.assertIs(e.distance_reward(q, [12, 100, 99], 100, incoming), incoming)
        self.assertIs(e.distance_reward("23 + 45", [12, 10, 99], 100, incoming), incoming)
        self.assertEqual(e.distance_reward(q, [e.INVALID, -3, 99], 100, incoming), [-1, -1, -.01])

    def test_schedule_excludes_previous_groups_and_holdout(self):
        kit = a/'project2_starterkit'
        rows = e.read_rows(kit/'train.csv')
        q = json.loads((a.parent/'result/configs'/e.PARENT/'questions.json').read_bytes())
        excluded = set(q['excluded']) | set(q['train'])
        r = e.choose_questions(rows, excluded)
        self.assertEqual(r, e.choose_questions(list(reversed(rows)), excluded))
        self.assertFalse({it['id'] for it in r} & (excluded | set(q['holdout'] if 'holdout' in q else q['probe'])))
        counts = Counter(e.template_of(it['expression']) for it in r)
        self.assertEqual(counts, {t:120 if t==e.pilot.HARD else 24 for t in e.TEMPLATES})
