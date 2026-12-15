"""T77 matched G8 pilot, with the same equations-only instruction and prose penalty."""
from collections import Counter
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace
from error_groups import distance_reward
from group_recipes import allocate_run, template_of
from group_workflow import drive_results, read_rows, split_rows, write_json
from partial_products import prose_words, prose_penalty, split_credit, split_tier
from place_value import linked_styles
from soft_gate_pilot import BASE_REVISION, HARD, adapter_hashes, hierarchy, train
from split_trial import ARM, PARENT, SOURCE, T66, WEIGHT, eligible_questions
from staged_rollouts import conversation
from reward import parse_answer, INVALID

ARMS = ("control","split")
STEPS = 30
TRAIN_SEED = 211
QUESTION_SEED = 7701


def messages(expression, template=None):
    prompt = conversation(expression, [], "onepass")
    prompt[0]["content"] += "\nWrite equations only. Do not repeat the instructions or explain the steps. The only word in your answer should be FINAL."
    return prompt


def adjust(expression, texts, gold, arm):
    preds = [parse_answer(t) for t in texts]
    original = distance_reward(expression, preds, gold, [hierarchy(expression,t,gold,1.1) for t in texts])
    words = [prose_words(t) for t in texts]
    values = [float(v)-prose_penalty(w) for v,w in zip(original,words)]
    tiers, bonuses = zip(*(split_credit(expression,t) for t in texts))
    applied = list(bonuses) if arm=="split" else [0.0]*len(texts)
    offset = [b-sum(applied)/len(applied) for b in applied]
    return dict(words=words,tiers=list(tiers),original=original,penalized=values,offset=offset,
                scale=1.0 if 0<preds.count(gold)<len(texts) else 0.25)


def wrapper(arm, labels, path):
    def wrap(parent):
        class Trainer(parent):
            def _generate_and_score_completions(self, inputs):
                import torch
                batch = super()._generate_and_score_completions(inputs)
                adv = batch["advantages"]
                if self.accelerator.num_processes!=1 or len(inputs)!=32:
                    raise ValueError("Expected four G8 groups on one L4")
                texts = self.processing_class.batch_decode(batch["completion_ids"],skip_special_tokens=True)
                new = adv.clone()
                with path.open("a") as stream:
                    for start in range(0,len(inputs),8):
                        end=start+8
                        expr=inputs[start]["expression"]
                        if any(r["expression"]!=expr for r in inputs[start:end]):
                            raise ValueError("Mixed expressions")
                        data=adjust(expr,texts[start:end],labels[expr],arm)
                        def normalize(values):
                            raw=adv.new_tensor(values)
                            return (raw-raw.mean())/(raw.std()+1e-4)*data["scale"]
                        if not torch.allclose(adv[start:end],normalize(data["original"]),atol=2e-5,rtol=2e-5):
                            raise RuntimeError("Decoded reward differs from the T67 baseline")
                        new[start:end]=normalize(data["penalized"])+adv.new_tensor(data["offset"])
                        stream.write(json.dumps(dict(update=self.state.global_step+1,expression=expr,**data,
                                                     advantages=new[start:end].tolist()))+"\n")
                batch["advantages"]=new
                return batch
        return Trainer
    return wrap


def evaluate_records(rows, records):
    if len(records)!=50 or [r["id"] for r in rows]!=[r["id"] for r in records]:
        raise ValueError("Expected the same 50 ordered target questions")
    counts=Counter()
    for r,out in zip(rows,records):
        q,t=r["expression"],out["completion"]
        final=parse_answer(t)
        if final!=out["prediction"] or not 1<=out["tokens"]<=128 or (not out["finished"] and out["tokens"]!=128):
            raise ValueError("Unexpected greedy output")
        exact=final==int(r["answer"])
        linked=bool(linked_styles(q,t))
        tier=split_tier(q,t)
        counts.update(questions=1,correct=exact,correct_linked=exact and linked,linked=linked,
                      capped=not out["finished"],reached_128=out["tokens"]==128,invalid=final==INVALID,
                      prose=prose_words(t)>0,one_or_more=tier>=1,both=tier>=2,summed=tier==3)
    return dict(counts)


def run(kit):
    import baseline,torch
    from group_model import predict
    from huggingface_hub import snapshot_download
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA L4":
        raise RuntimeError("T77 requires the existing NVIDIA L4")
    root=drive_results();cfg=root/"configs";source=root/"checkpoints"/PARENT/SOURCE
    previous=json.loads((cfg/PARENT/"run.json").read_bytes())
    hashes=adapter_hashes(source)
    if previous["stage"]!="complete" or hashes!=previous["fit"][ARM]["hashes"] or hashes["adapter_model.safetensors"]!=WEIGHT:
        raise ValueError("Unexpected T67 step-60 checkpoint")
    baseline.MODEL=snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",revision=BASE_REVISION,local_files_only=True)
    exclusions=json.loads((cfg/T66/"questions.json").read_bytes())["excluded"]
    parent_train=set(json.loads((cfg/PARENT/"questions.json").read_bytes())["train"])
    rows=eligible_questions(read_rows(kit/"train.csv"),exclusions)
    selected=Random(QUESTION_SEED).sample([r for r in rows if r["id"] not in parent_train],4*STEPS)
    labels={r["expression"]:int(r["answer"]) for r in selected}
    hold=[r for r in split_rows(kit,"holdout") if template_of(r["expression"])==HARD]
    hold_ids=[r["id"] for r in hold]
    if len(labels)!=120 or len(hold)!=50 or set(labels)&{r["expression"] for s in ("holdout","validation") for r in split_rows(kit,s)}:
        raise ValueError("Question split differs")
    if hold_ids!=json.loads((cfg/T66/"questions.json").read_bytes())["probe"]:
        raise ValueError("Held-out questions differ from T66")
    if any(cfg.glob("*_D_grpo-reward-sampling-T77-fromT67-partial-products*/run.json")):
        raise FileExistsError("T77 already registered on Drive")
    dest=allocate_run(cfg,"D_grpo-reward-sampling","T77","T67",notebook_feature="partial-products")
    rid=dest.name;Path("/content/t77-id.txt").write_text(rid)
    log=root/"logs"/rid;log.mkdir(parents=True,exist_ok=False)
    write_json(dest/"questions.json",dict(train=[r["id"] for r in selected],holdout=hold_ids,excluded=sorted(exclusions)))
    st=dict(run_id=rid,parent=PARENT,source=SOURCE,source_hashes=hashes,base_revision=BASE_REVISION,
            gpu=torch.cuda.get_device_name(),prompt=messages("{expression}")[0]["content"],steps=STEPS,group_size=8,
            question_seed=QUESTION_SEED,seed=TRAIN_SEED,temperature=1,learning_rate=1e-5,beta=0,max_new_tokens=128,
            fit={},metrics={},prose="0.35 first word plus 0.05 per additional word capped at 0.55",
            split_bonus=[0,0.02,0.07,0.10],invalid_bonus_fraction=0.25)
    def report(stage,**fields):
        st.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
        write_json(dest/"run.json",st)
        print(rid,stage,fields,flush=True)
    try:
        for arm in ("parent",*ARMS):
            target=source if arm=="parent" else root/"checkpoints"/rid/arm/"step-0030"
            if arm!="parent":
                if adapter_hashes(source)!=hashes:raise RuntimeError("Source changed")
                def progress(stage,**fields):report(arm+" "+stage,**fields)
                progress("training",groups_generated=0)
                st["fit"][arm]=train(source,target,selected,log/(arm+".jsonl"),progress,1.1,
                                     updates=STEPS,group_rewards=distance_reward,render_prompt=messages,train_seed=TRAIN_SEED,
                                     trainer_wrapper=wrapper(arm,labels,log/(arm+"-rewards.jsonl")))
                gc.collect();torch.cuda.empty_cache()
            report("greedy "+arm)
            path=root/"evaluations/holdout"/rid/arm/"predictions.csv"
            predict(SimpleNamespace(dtype="auto",kit=kit,adapter=target,split="holdout",prompt="standard",output=path,
                                    max_new_tokens=128),rows=hold,render_prompt=messages)
            records=[json.loads(l) for l in path.with_suffix(".jsonl").read_bytes().splitlines()]
            st["metrics"][arm]=evaluate_records(hold,records)
            gc.collect();torch.cuda.empty_cache()
            report("scored "+arm)
        if adapter_hashes(source)!=hashes:raise RuntimeError("Source changed after training")
        report("complete")
    except Exception as error:
        report("failed",error=repr(error))
        raise


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
