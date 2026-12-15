import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0,str(TOOLS))
try:
    import torch
except ImportError:
    torch = None
from miss_suppression import ARMS, group_advantages, group_trainer


@unittest.skipUnless(torch is not None,'requires torch')
class SignedAdvantageTests(unittest.TestCase):
    def test_unchanged_when_ineligible_and_for_control(self):
        source = torch.tensor([1.,-1.,1.,-1.,1.,-1.,1.,-1.])
        for arm in ARMS:
            self.assertTrue(torch.equal(source,group_advantages(source,arm,False)))
        self.assertTrue(torch.equal(source,group_advantages(source,'control',True)))

    def test_negative_rule_keeps_order_and_mass(self):
        a = torch.tensor([1.,1.,1.,0.,0.,-1.,-1.,-1.])
        out = group_advantages(a,'negative',True)
        self.assertTrue(torch.all(out<=0))
        self.assertEqual(out[0].item(),0.)
        self.assertAlmostEqual(a.abs().sum().item(),out.abs().sum().item(),places=5)
        self.assertTrue(torch.equal(torch.sign(a[:,None]-a),torch.sign(out[:,None]-out)))
        self.assertTrue(torch.equal(group_advantages(a,'omit',True),torch.zeros_like(a)))

    def test_flat_failures(self):
        flat = torch.zeros(8)
        self.assertTrue(torch.equal(flat,group_advantages(flat,'negative',True)))
        residue = torch.full((8,),0.00015)
        self.assertTrue(torch.equal(flat,group_advantages(residue,'negative',True)))
        with self.assertRaises(ValueError):
            group_advantages(torch.ones(8),'negative',True)

    def test_future_trl_shape_change_is_rejected(self):
        with self.assertRaises(ValueError):
            group_advantages(torch.ones(7),'negative',True)

    def test_actual_callback_only_modifies_all_wrong_target(self):
        qs = ['73 * 78 - 70','15 * 40 - 11','25 + 36','72 * 21 - 14']
        labels = dict(zip(qs,[100,100,100,100]))
        defaults = torch.tensor([.3,.1,-.2,.3,-.1,-.1,-.1,-.2]).repeat(4)
        texts = ['FINAL: 99']*8+['FINAL: 100']+['FINAL: 99']*15+['FINAL: 100']*8
        class Fake:
            state = SimpleNamespace(global_step=2)
            accelerator = SimpleNamespace(num_processes=1)
            processing_class = SimpleNamespace(batch_decode=lambda ids,skip_special_tokens:texts)
            def _generate_and_score_completions(self,inputs):
                return {'advantages':defaults.clone(),'completion_ids':list(range(32))}
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'groups.jsonl'
            cls = group_trainer('negative',labels,p)(Fake)
            out = cls()._generate_and_score_completions([{'expression':q} for q in qs for _ in range(8)])
            self.assertTrue(torch.equal(out['advantages'][8:],defaults[8:]))
            self.assertTrue(torch.all(out['advantages'][:8]<=0))
            saved = [json.loads(line) for line in p.read_text().splitlines()]
            self.assertEqual([r['eligible'] for r in saved],[True,False,False,False])
            self.assertEqual([r['expression'] for r in saved],qs)
            self.assertEqual(saved[0]['after'],out['advantages'][:8].tolist())
