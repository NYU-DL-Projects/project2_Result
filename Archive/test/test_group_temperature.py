from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import sys
archive = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(archive / "tools"))
import torch
from group_temperature import make_schedule,scheduled_temperature,prior_hits

class TemperatureTests(unittest.TestCase):
    def setUp(self):
        self.target={f't{i}':i%9 for i in range(250)}
        self.texts=list(self.target)+[f'a{i}' for i in range(250)]
        self.schedule,self.arms=make_schedule(self.texts,self.target,73)
    def test_fixed_budget_and_reproducible_assignment(self):
        self.assertEqual(len(set(q for b in self.schedule for q in b)),500)
        self.assertEqual((self.schedule,self.arms),make_schedule(list(reversed(self.texts)),dict(reversed(list(self.target.items()))),73))
        low=self.arms['hard_hot']
        self.assertLessEqual(max(self.target[q] for q in low),min(self.target[q] for q in self.target if q not in low))
        for arm,heated in self.arms.items():
            self.assertEqual(len(heated),0 if arm=='ordinary' else 64)
            self.assertTrue(all(not(set(b)&heated) or set(b)<=heated for b in self.schedule))
        self.assertFalse(set(self.schedule[0])&set(self.target))
    def test_gradient_and_sampler_use_the_same_temperature(self):
        class Fake:
            shuffle_dataset=True;temperature=1.;beta=0;use_vllm=False;accelerator=SimpleNamespace(num_processes=1)
            def __init__(self):self.state=SimpleNamespace(global_step=0);self.generation_config=SimpleNamespace(temperature=1.)
            def _get_train_sampler(self,dataset=None):return self.shuffle_dataset
            def _generate_and_score_completions(self, inputs):
                self.generation=(self.temperature,self.generation_config.temperature,[r['expression'] for r in inputs])
                return {'completion_ids':torch.zeros(32,2,dtype=torch.long)}
            def _compute_loss(self, model, inputs):
                return (self.temperature,self.generation_config.temperature)
        arm='hard_hot';hot=self.arms[arm]
        ix=next(i for i,b in enumerate(self.schedule) if set(b)<=hot)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'log'
            obj=scheduled_temperature(arm,self.schedule,hot,path)(Fake)()
            self.assertFalse(obj._get_train_sampler());self.assertTrue(obj.shuffle_dataset)
            obj.state.global_step=ix;batch=obj._generate_and_score_completions([{'expression':q} for q in self.schedule[ix] for _ in range(8)])
            self.assertEqual((1.4,1.4,[q for q in self.schedule[ix] for _ in range(8)]),obj.generation)
            self.assertEqual(obj.temperature,1.);self.assertEqual(obj.generation_config.temperature,1.)
            self.assertEqual(obj._compute_loss(None,{'temperature_tenths':batch['temperature_tenths'][::2]}),(1.4,1.4))
            self.assertEqual(obj.temperature,1.);self.assertEqual([(r['event'],r['temperature']) for r in map(json.loads,path.read_text().splitlines())],[('rollout',1.4),('gradient',1.4)])
            with self.assertRaises(ValueError):obj._compute_loss(None,{'temperature_tenths':torch.tensor([10,14])})

    def test_prior_uses_only_terminal_outcomes_and_requires_full_training_pool(self):
        labels={q:7 for q in self.texts}
        records=[{"expression":q, "texts":["FINAL: 7"]*(i%9)+["FINAL: 77"]*(8-i%9)}
                 for i,q in enumerate(self.texts)]
        parse=lambda text:int(text.split(":")[-1])
        self.assertEqual(prior_hits(records,labels,self.target.__contains__,parse), self.target)
        with self.assertRaises(ValueError):
            prior_hits(records[:-1],labels,self.target.__contains__,parse)
        with self.assertRaises(ValueError):
            prior_hits(records+[records[0]],labels,self.target.__contains__,parse)
