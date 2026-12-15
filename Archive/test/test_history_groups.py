"""Final-answer baseline calculations and controls."""
from pathlib import Path
import sys
import unittest

a = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(a/'tools'), str(a/'project2_starterkit')]
import history_groups as h

class HistoryTests(unittest.TestCase):
    def test_probability_uses_only_prior_pool(self):
        questions = [f'{n//20+10} * {n%20+10} - 12' for n in range(250)]
        rows = [dict(expression=q,texts=['FINAL: 1']*(i%9)+['FINAL: 0']*(8-i%9)) for i,q in enumerate(questions)]
        labels = dict.fromkeys(questions,1)
        local, pooled = h.training_priors(rows,labels)
        self.assertEqual(local[questions[0]],0.1)
        self.assertEqual(local[questions[8]],0.9)
        self.assertAlmostEqual(pooled, (sum(i%9 for i in range(250))+1)/2002)
        with self.assertRaises(ValueError):
            h.training_priors(rows[:-1],labels)
        with self.assertRaises(ValueError):
            h.training_priors(rows+rows[:1],labels)

    def test_shift_and_policy_control(self):
        q='23 * 14 - 12'
        probs={q:.8}
        for hits in (0,4,8):
            self.assertEqual(h.adjustment(hits,8,.8), {0:-.4,4:0.0,8:0.5*(1-.8)}[hits])
            outcomes=[100]*hits + [10]*(8-hits)
            self.assertEqual(h.offsets_for('control',probs,.4)(q,outcomes,100),[0.0]*8)
            for arm,p in [('question',.8),('global',.4)]:
                self.assertEqual(h.offsets_for(arm,probs,.4)(q,outcomes,100), [h.adjustment(hits,8,p)/.25]*8)
                self.assertEqual(h.offsets_for(arm,probs,.4)('11 + 14',outcomes,100), [0.0]*8)

    def test_endpoint_eligibility_and_ties(self):
        def score(x,y):return {'all':{'correct':x},'templates':{h.pilot.HARD:{'correct':y}}}
        metrics={k:score(280,31) for k in ['parent',*h.ARMS]}
        metrics['question']=score(282,30)
        self.assertEqual(h.select_endpoint(metrics),'parent')
        metrics['global']=metrics['control']=score(281,31)
        self.assertEqual(h.select_endpoint(metrics),'control')
        metrics['question']=score(281,32)
        self.assertEqual(h.select_endpoint(metrics),'question')
