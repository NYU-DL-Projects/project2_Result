"""Re-score the two frozen training collections; verify raw inputs and avoid recounting the reused G8 block."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from group_workflow import read_rows
from place_value import score_draws
from split_trial import eligible_questions, PARENT, SOURCE, T66, WEIGHT


T76_RUN = "12-06-15-49_D_grpo-reward-sampling-T76-fromT67-split-bonus"
Q21_RUN = "12-06-17-26_D_grpo-reward-sampling-Q21-fromT67-staged-split"


def rescore(root, kit):
    proof = {}
    union = set()
    exclusions = json.loads((root/"configs"/T66/"questions.json").read_bytes())["excluded"]
    rows = eligible_questions(read_rows(kit/"train.csv"), exclusions)
    ids = [r["id"] for r in rows]
    labels = {r["expression"]: int(r["answer"]) for r in rows}
    assert len(labels) == len(ids) == 248
    for rid in (T76_RUN, Q21_RUN):
        audit = json.loads((root/"evaluations/checks"/(rid+"_verification.json")).read_bytes())
        if audit["source_run"] != PARENT or audit["source_hashes"]["adapter_model.safetensors"] != WEIGHT:
            raise ValueError("Unexpected source checkpoint")
        def verified(relative):
            data = (root/relative).read_bytes()
            if sha256(data).hexdigest() != audit["hashes"][str(relative)]:
                raise ValueError(f"Hash mismatch for {relative}")
            return data
        cfg = Path("configs")/rid
        if json.loads(verified(cfg/"questions.json"))["train"] != ids:
            raise ValueError("Question identity mismatch")
        state = json.loads(verified(cfg/"run.json"))
        if state["source"] != SOURCE:
            raise ValueError("Unexpected checkpoint path")
        arms = ("first","second","either","wide-ordinary","wide-hot") if rid == T76_RUN else ("onepass","staged")
        retained = set()
        panels = {}
        counts = Counter()
        for arm in arms:
            rel = Path("evaluations/train")/rid/(arm+".jsonl")
            records = [json.loads(l) for l in verified(rel).splitlines()]
            n = 32 if arm.startswith("wide-") else 8
            if Counter((r["expression"],r["draw"]) for r in records) != Counter((q,i) for q in labels for i in range(n)):
                raise ValueError(f"Incomplete draw group in {rel}")
            if rid == T76_RUN and arm == audit["wide_sampling"]["prompt"]:
                initial = {(r["expression"],r["draw"]):r for r in records}
            if arm == "wide-ordinary":
                repeated = {(r["expression"],r["draw"]):r for r in records if r["draw"]<8}
                if repeated != initial:
                    raise ValueError("Reused G8 draws differ")
                records = [r for r in records if r["draw"]>=8]
            scoring = score_draws(records,labels)
            panels[arm] = dict(**scoring, sha256=audit["hashes"][str(rel)])
            retained.update(scoring["distinct"])
            counts.update(scoring["counts"])
        proof[rid] = dict(counts=dict(counts), expressions=sorted(retained), panels=panels)
        union.update(retained)
    return dict(parent=PARENT,checkpoint=SOURCE,weight_sha256=WEIGHT,threshold=30,
                questions=len(labels),sources=proof,expressions=sorted(union),distinct=len(union),
                passed=len(union)>=30,reused_draws_excluded=1984)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--result",type=Path,required=True)
    parser.add_argument("--kit",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    proof=rescore(args.result,args.kit)
    args.output.write_text(json.dumps(proof,indent=2)+"\n")
    print(proof["distinct"],"distinct of",proof["questions"])
    for rid,metrics in proof["sources"].items():
        print(rid,metrics["counts"],len(metrics["expressions"]))
