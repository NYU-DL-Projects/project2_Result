import sys
from pathlib import Path
import unittest

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/n) for n in ('tools','project2_starterkit')]
from observed_result_branches import choose_observed, observed_shifts


class ObservedBranches(unittest.TestCase):
    def test_confirmed_minority_fork_uses_only_terminal_labels(self):
        texts=['12 * 7 = 999\nFINAL: 6']*2+['12 * 7 = 998\nFINAL: 8']*6
        g=dict(texts=texts,ids=[[ord(c) for c in t] for t in texts])
        p=choose_observed(g,6,list(map(ord,'0123456789')))
        self.assertEqual(p['natural_counts'],[6,2])
        self.assertEqual(p['choices'],[ord('8'),ord('9')])
        self.assertEqual(''.join(map(chr,p['prefix'])),'12 * 7 = 99')
        g['probe']=p
        p['texts']=[['FINAL: 8']*4,['FINAL: 6']*4]
        self.assertEqual(observed_shifts(g,6),[4.]*2+[-4.]*6)
        p['texts'].reverse()
        self.assertEqual(observed_shifts(g,6),[0.]*8)

    def test_only_greedy_losing_choice_is_eligible(self):
        seqs = ['22 * 3 = 66\nFINAL: 66'] * 2 + ['22 * 3 = 96\nFINAL: 96'] * 6
        group = dict(texts=seqs, ids=[list(map(ord,t)) for t in seqs])
        digits = list(map(ord,'0123456789'))
        match = choose_observed(group,66,digits,greedy_ids=group['ids'][-1])
        self.assertEqual(match['choices'],[ord('6'),ord('9')])
        self.assertIsNone(choose_observed(group,66,digits,greedy_ids=group['ids'][0]))
