from pathlib import Path
import sys
import unittest
from unittest.mock import patch

archive = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(archive/"tools"),str(archive/"project2_starterkit")]
from adaptive_final_credit import distance_offsets
from adaptive_rollouts import collect
from written_digit_forks import fork_positions

Q = "42 * 73 - 50"

def linked(final):
    return f"42 * 70 = 41\n42 * 3 = 62\n41 + 62 = 93\n93 - 50 = {final}\nFINAL: {final}"


class AdaptiveTest(unittest.TestCase):
    def test_retry_only_after_eight_misses(self):
        rows = [dict(expression=Q, answer=3016),dict(expression="2 + 2",answer=4)]
        def fake(model,tok,policy,selected,messages,seed):
            return [dict(prompt=[1],ids=[[1]]*8,texts=[linked(3015) if r is rows[0] else "FINAL: 4"]*8)
                    for r in selected]
        with patch("adaptive_rollouts.draw",side_effect=fake) as draw:
            groups=collect(None,None,None,rows,None,5)
        self.assertEqual([len(g["texts"]) for g in groups],[16,8])
        self.assertEqual(draw.call_args_list[1].args[3],[rows[0]])
        self.assertEqual(draw.call_count,2)

    def test_cap_zeros_and_wrong_arithmetic(self):
        texts=[linked(3015)]*7+[linked(2915)]*7+["unparsed","FINAL: 3015"]
        offsets=distance_offsets(Q,texts,3016)
        self.assertGreater(offsets[0],0)
        self.assertLess(offsets[7],0)
        self.assertAlmostEqual(sum(offsets),0)
        self.assertEqual(offsets[-2:],[0.,0.])
        self.assertEqual(distance_offsets(Q,texts[:8],3016),[0.]*8)
        texts[-1]=linked(3016)
        self.assertEqual(distance_offsets(Q,texts,3016),[0.]*16)
        _,_,pos=fork_positions(Q,texts,3016,group_size=16)
        self.assertTrue(pos[-1])

    def test_never_retries_a_success(self):
        with self.assertRaises(ValueError):
            distance_offsets(Q,[linked(3016)]*16,3016)
