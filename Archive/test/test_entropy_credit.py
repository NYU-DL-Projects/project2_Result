from pathlib import Path
import sys,unittest
import torch
a=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(a/'tools'),str(a/'project2_starterkit')]
from entropy_credit import token_entropies,token_weights

class EntropyTests(unittest.TestCase):
    def test_only_generated_positions_receive_mass(self):
        e=torch.tensor([.2,0,.3,.1,.5,.4,.01,.25,.14,.02])
        rng=torch.Generator().manual_seed(73)
        w,chosen=token_weights(e,'entropy',rng)
        self.assertEqual(chosen,[4,5])
        self.assertTrue(torch.equal(w,torch.tensor([.5,.5,.5,.5,3.,3.,.5,.5,.5,.5])))
        self.assertTrue(torch.equal(token_weights(e,'control',rng)[0],torch.ones_like(e)))

    def test_equal_entropy_and_short_completion(self):
        rng=torch.Generator().manual_seed(73)
        for n in (1,2,11,128):
            w,selected=token_weights(torch.ones(n),'entropy',rng)
            self.assertEqual(selected,list(range((n+4)//5)))
            self.assertAlmostEqual(w.sum().item(),n,places=4)

    def test_random_mask_does_not_affect_sampler_rng(self):
        rng=torch.Generator().manual_seed(73);before=torch.get_rng_state()
        e=torch.arange(23).float()
        w,c=token_weights(e,'random',rng);w2,c2=token_weights(e,'random',torch.Generator().manual_seed(73))
        self.assertEqual(c,c2);self.assertEqual(len(c),5);self.assertEqual(len(set(c)),5)
        self.assertAlmostEqual(w.sum().item(),23,places=4)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_entropy_matches_categorical_and_ignores_constant_shift(self):
        x=torch.linspace(-5,5,198).view(22,9)
        y=token_entropies(x,0.7)
        self.assertTrue(torch.allclose(y,torch.distributions.Categorical(logits=x/.7).entropy(),atol=1e-6))
        self.assertTrue(torch.allclose(y,token_entropies(x+5,.7),atol=1e-6))

    def test_only_target_token_gradients_change(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import json
        from entropy_credit import position_trainer
        class FakePolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Uniform logits at position 1 give maximum entropy. Last row cannot predict a completion token.
                self.logits=torch.nn.Parameter(torch.tensor([[[5.,-5.],[0.,0.],[8.,-8.],[4.,-4.],[0.,9.]]]*2))
            def forward(self, input_ids, attention_mask, logits_to_keep):
                return SimpleNamespace(logits=self.logits[:,-logits_to_keep:])
        class Base:
            beta=0;args=SimpleNamespace(use_liger_loss=False);temperature=1.
            state=SimpleNamespace(global_step=0)
            processing_class=SimpleNamespace(convert_ids_to_tokens=lambda ids:[str(k) for k in ids])
            accelerator=SimpleNamespace(num_processes=1)
            def _generate_and_score_completions(self, inputs):
                return dict(completion_ids=torch.tensor([[0]*4]*2),completion_mask=torch.tensor([[1,1,1,0],[1,1,0,0]]),
                            advantages=torch.tensor([1.,-.25]))
            def _get_per_token_logps(self, model, ids, mask, keep, batch_size=None):
                logits=model(input_ids=ids,attention_mask=mask,logits_to_keep=keep+1).logits[:,:-1]
                return logits.log_softmax(-1)[:,:,0]
            def _compute_loss(self, model, inputs):
                logp=self._get_per_token_logps(model,inputs['completion_ids'],inputs['completion_mask'],4)
                return (logp*inputs['completion_mask']*inputs['advantages'][:,None]).sum()
        with TemporaryDirectory() as folder:
            logs=Path(folder)
            def run(mode):
                trainer=position_trainer(mode,logs/mode)(Base)()
                model=FakePolicy();batch=trainer._generate_and_score_completions([{'expression':'23 * 46 - 17'},{'expression':'23 + 14'}])
                trainer._compute_loss(model,batch).backward()
                return model.logits.grad,json.loads((logs/mode).read_text())
            baseline,_=run('control');treatment,rec=run('entropy')
            self.assertEqual(rec['selected'],[1]);self.assertEqual(rec['rollout_index'],0)
            self.assertEqual(len(rec['entropy']),3)
            w=baseline.new_tensor([.5,2.,.5,1.,1.])
            self.assertTrue(torch.allclose(treatment[0],baseline[0]*w[:,None]))
            self.assertTrue(torch.equal(treatment[1],baseline[1]))
