from pathlib import Path
import sys
import unittest
archive=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(archive/"tools"),str(archive/"project2_starterkit")]
import torch
from working_entropy import rhs_digits,weights_for

class WorkingEntropyTests(unittest.TestCase):
    def test_only_written_digits_after_equals_before_final(self):
        t=['1','*','9','Ġ=','Ġ','2','Ċ','9','-','8','=','not','1','Ċ','FINAL',':','Ġ9','<|im_end|>']
        # 'not1' still contains a digit token; this is a deliberately permissive syntactic mask.
        self.assertEqual([i for i,b in enumerate(rhs_digits(t)) if b],[5,12])
        self.assertEqual(rhs_digits(['1','=','Ċ2','Ċ','=','Ġ3']),[False,False,False,False,False,True])
    def test_plain_numbers_on_final_never_qualify(self):
        self.assertEqual(rhs_digits(['FINAL',':','Ġ5','Ċ','=','1']),[False]*6)
    def test_budget_fallback_and_normalization(self):
        t=['1','*','2','=','9','Ċ','FINAL',':','Ġ','9','<|im_end|>']
        e=torch.arange(11,dtype=torch.float)
        for m,expected in [('global20',[8,9,10]),('global10',[9,10]),('working10',[4,10])]:
            w,s=weights_for(t,e,m);self.assertEqual(s,expected);self.assertAlmostEqual(w.sum().item(),len(t),places=5)
    def test_tie_break_matches_t70(self):
        from entropy_credit import token_weights
        e=torch.tensor([1.,1.,0.,1.,3.,2.,1.]);t=['8']*len(e)
        a,b=token_weights(e,'entropy',None)
        c,d=weights_for(t,e,'global20')
        self.assertEqual(b,d);self.assertTrue(torch.equal(a,c))
    def test_no_working_digit_falls_back_to_global10(self):
        tokens=['1']*47;e=torch.linspace(0,1,47)
        self.assertEqual(weights_for(tokens,e,'global10')[1],weights_for(tokens,e,'working10')[1])

    def test_custom_weights_reach_only_active_completion_gradients(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from entropy_credit import position_trainer
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Position 0 is the most uncertain, yet the only generated RHS digit is at 2.
                values=torch.tensor([0.,1.,2.,1.,1.])
                self.values=torch.nn.Parameter(torch.stack((values,-values),dim=1).repeat(2,1,1))
            def forward(self):
                return SimpleNamespace(logits=self.values)
        class Trainer:
            state=SimpleNamespace(global_step=0)
            accelerator=SimpleNamespace(num_processes=1)
            processing_class=SimpleNamespace(convert_ids_to_tokens=lambda ids:[('1','=','9','<|im_end|>')[i] for i in ids])
            beta=0;temperature=1.;args=SimpleNamespace(use_liger_loss=False)
            def _generate_and_score_completions(self,inputs):
                return dict(completion_ids=torch.tensor([[0,1,2,3],[0,1,2,3]]),
                            completion_mask=torch.tensor([[1,1,1,0],[1,1,1,0]]),advantages=torch.ones(2))
            def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
                return model().logits[:,:-1].log_softmax(-1)[:,:,0]
            def _compute_loss(self,model,inputs):
                return (self._get_per_token_logps(model,inputs['completion_ids'],inputs['completion_mask'],4)*inputs['completion_mask']).sum()
        with TemporaryDirectory() as tmp:
            def grad(mode,cb=None):
                path=Path(tmp)/mode
                wrapper=position_trainer(mode,path,choose_weights=cb)
                trainer=wrapper(Trainer)();model=Model()
                batch=trainer._generate_and_score_completions([dict(expression='23 * 46 - 17'),dict(expression='23 + 14')])
                trainer._compute_loss(model,batch).backward()
                return model.values.grad,json.loads(path.read_text())['selected']
            ref,_=grad('control')
            global_g,global_sel=grad('global10',weights_for)
            work_g,work_sel=grad('working10',weights_for)
            self.assertEqual((global_sel,work_sel),([0],[2]))
            self.assertTrue(torch.allclose(work_g[0],ref[0]*torch.tensor([.5,.5,2.,1.,1.])[:,None]))
            self.assertTrue(torch.allclose(global_g[0],ref[0]*torch.tensor([2.,.5,.5,1.,1.])[:,None]))
            self.assertTrue(torch.equal(work_g[1],ref[1]))
