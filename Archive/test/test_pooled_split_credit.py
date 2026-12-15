from pathlib import Path
import sys,unittest
import torch
archive = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(archive / "tools"), str(archive / "project2_starterkit")]
from pooled_schedule import training_batches, ScheduledSampler
from pooled_split_credit import beyond_quartets, combined_terms

def example(first,final):
    return f"24 * 70 = {first}\n24 * 3 = 6\n{first} + 6 = 7\n7 - 18 = {final}\nFINAL: {final}"

class PoolChecks(unittest.TestCase):
    def test_unchanged_when_every_group_is_already_mixed(self):
        a,b=example(51,100),example(54,99)
        delta,pos=beyond_quartets("24 * 73 - 18",[[a,b]*4 for _ in range(4)],100)
        self.assertFalse(any(delta));self.assertFalse(any(pos))

    def test_singleton_winner_can_contrast_with_separate_group(self):
        a,b=example(51,100),example(54,99)
        groups=[[a]+[b]*7]+[[b]*8 for _ in range(3)]
        delta,pos=beyond_quartets("24 * 73 - 18",groups,100)
        self.assertGreater(delta[0],0);self.assertTrue(all(x<0 for x in delta[8:]))
        self.assertTrue(all(p=={1} for p in pos[8:]))
        self.assertTrue(all(x==0 for x in delta[1:8]))
        self.assertAlmostEqual(sum(delta),0)
        flipped,_=beyond_quartets("24 * 73 - 18",groups,99)
        for x,y in zip(delta,flipped):self.assertAlmostEqual(x,-y)
        # Linked algebraic strings intentionally contain arbitrary intermediate numbers.
        d,_=beyond_quartets("24 * 73 - 18",[[a]*8]*4,100)
        self.assertFalse(any(d))

    def test_nonlinked_and_anchor_questions_get_no_addition(self):
        a,b=example(51,100),example(54,99)
        ds,_=beyond_quartets("24 * 73 - 18",[[a]*8]+[["FINAL: 99"]*8]*3,100)
        self.assertFalse(any(ds))
        ds,_=beyond_quartets("24 + 73",[[a]*8]+[[b]*8]*3,100)
        self.assertFalse(any(ds))

    def test_combined_weight_matches_sum_before_and_after_shuffle(self):
        delta=torch.tensor([0.5,-.7,0.,0.])
        weights=torch.tensor([[0.,8.],[4.,4.],[0.,0.],[0.,0.]])
        new=[.2,0.,-1.,0.]; nw=torch.tensor([[8.,0.],[0.,0.],[0.,8.],[0.,0.]])
        total,matrix=combined_terms(delta,weights,new,nw)
        torch.testing.assert_close(matrix.sum(1),torch.tensor([8.,8.,8.,0.]))
        idx=torch.tensor([1,3,0,2]);torch.testing.assert_close(total[idx,None]*matrix[idx],(delta[:,None]*weights+torch.tensor(new)[:,None]*nw)[idx])
        with self.assertRaises(ValueError):combined_terms(delta,weights,[-1.,0.,0.,0.],nw)

    def test_schedule_has_exact_current_batch_repeats_and_lengths(self):
        rows=[dict(expression=f"q{i}") for i in range(16)]
        focus={"q1","q10","q12","q15"}
        batches=training_batches(rows,focus,7);qs=[r['expression'] for r in rows]
        self.assertEqual(len(batches),11);self.assertEqual(batches,training_batches(rows,focus,7))
        for q in qs:self.assertEqual(sum(group.count(q) for group in batches),8 if q in focus else 1)
        sampler=ScheduledSampler(qs,batches,2);idx=list(sampler)
        self.assertEqual(len(idx),len(sampler))
        for i,b in enumerate(batches):
            expected=[qs.index(q) for q in b for _ in range(8)]
            self.assertEqual(idx[i*64:(i+1)*64],expected*2)
if __name__=='__main__':unittest.main()
