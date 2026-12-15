import sys
import unittest
from pathlib import Path
a=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(a/"tools"),str(a/"project2_starterkit")]
from greedy_rescue_grpo import hard_panel, select_draw_panel, summarize_rescues


class RescueScreenTests(unittest.TestCase):
    def test_select_only_original_greedy_errors_and_matched_anchors(self):
        rows=[dict(id=str(i),expression=f"42 * {30+i} - 18",answer="61") for i in range(1,10)]
        preds=[dict(id=r["id"],prediction=71 if i==3 else 61,
                    completion="FINAL: 71" if i==3 else "FINAL: 61") for i,r in enumerate(rows)]
        excluded=dict(rows[0],expression="42 * 30 - 18")
        self.assertEqual(hard_panel([excluded,*rows]),rows)
        misses,selected=select_draw_panel(rows,preds)
        self.assertEqual(misses,{rows[3]["expression"]:71})
        self.assertEqual({r["id"] for r in selected},{r["id"] for r in rows})
        self.assertEqual(summarize_rescues([],[],misses)["comparisons"],0)
        with self.assertRaises(ValueError):select_draw_panel(rows,preds[::-1])

    def test_textual_fork_material_and_anchor(self):
        q="42 * 73 - 15"
        rows=[dict(expression=q,answer="61")]
        def t(x,end):
            return f"42 * 70 = 111\n42 * 3 = 222\n111 + 222 = {x}\n{x} - 15 = {end}\nFINAL: {end}"
        groups=[dict(expression=q,texts=[t("510","61")]*4+[t("520","71")]*4)]
        result=summarize_rescues(rows,groups,{q:71})
        self.assertEqual([result[k] for k in ["sampled_rescues","material_groups","positive_draws","negative_draws"]],[1,1,4,4])
        self.assertEqual(summarize_rescues(rows,groups,{})["anchor_coverage"],1)
