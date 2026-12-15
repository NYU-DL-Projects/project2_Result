"""T56: teach equation syntax, then optimize the supplied final answers."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic
from types import SimpleNamespace
import gc
import json
import re

from chain_pair import BASE_REVISION, SEED, adapter_hashes, common_args
from group_recipes import TEMPLATES, allocate_run, recipe, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import INVALID, parse_answer

PARENT = "12-04-23-31_C_sft-grpo-T48-fromT35-chain"
WEIGHTS = "78db1fc5b09926734375dcf9d23244ee92209da14414620843360730fede8723"
SAMPLES = "b4767c01c692f0d8b11e1a7c266d762d2d4b2e5ff6d1c7400bb231456f38a4a5"
PROMPT = ("Calculate {expression}. Use standard order of operations. Write one or more calculation lines. "
          "Write each operation as number operator number = number. Use one equation per line. "
          "On a separate last line write FINAL: followed by the integer answer. "
          "To multiply two two-digit numbers, split the second number into tens and ones, "
          "multiply by each part, then add the partial products.")
INT = r"[+-]?[0-9]+"
EQUATION = re.compile(rf"({INT})[ \t]*([+*\-])[ \t]*({INT})[ \t]*=[ \t]*({INT})")
FINAL = re.compile(rf"FINAL:[ \t]*({INT})")
CHECKS = (50, 100, 150)


def messages(expression, template=None):
    return [{"role": "user", "content": PROMPT.format(expression=expression)}]


def strict_trace(text):
    lines = text.strip().splitlines()
    return (len(lines) >= 2 and FINAL.fullmatch(lines[-1].strip()) is not None
            and all(EQUATION.fullmatch(line.strip()) is not None for line in lines[:-1]))


def training_reward(text, answer):
    predicted = parse_answer(text)
    if predicted == INVALID:
        return 0.0
    return (9 * int(predicted == int(answer)) + int(strict_trace(text))) / 10


def demonstrations(samples, eligible):
    by_type = defaultdict(dict)
    for line in samples.splitlines():
        sample = json.loads(line)
        key = sample["id"]
        row = eligible[key]
        text = sample["completion"].strip()
        if sample["finished"] and strict_trace(text) and parse_answer(text) == int(row["answer"]):
            by_type[template_of(row["expression"])].setdefault(key, {"id":key, "sample":sample["sample"], "text":text})
    rng = Random(SEED)
    selected = []
    for kind in TEMPLATES:
        pool = list(by_type[kind].values())
        selected.extend(rng.sample(pool, min(100, len(pool))))
    rng.shuffle(selected)
    return selected, {kind:len(by_type[kind]) for kind in TEMPLATES}


def masked_example(tokenizer, expression, text):
    """Offsets refer to the verbatim completion. Mask all working integer spans, including signs."""
    if not strict_trace(text):
        raise ValueError("Expected a strict training trace")
    prefix = tokenizer.apply_chat_template(messages(expression), tokenize=True, add_generation_prompt=True)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    hidden = set()
    offset = 0
    for line in text.splitlines(keepends=True)[:-1]:
        match = EQUATION.fullmatch(line.strip())
        start = offset + len(line) - len(line.lstrip())
        for group in (1, 3, 4):
            hidden.update(range(start+match.start(group), start+match.end(group)))
        offset += len(line)
    labels = [(-100 if any(pos in hidden for pos in range(lo,hi)) else token)
              for token,(lo,hi) in zip(encoded.input_ids, encoded.offset_mapping, strict=True)]
    return {"input_ids":prefix + encoded.input_ids + [tokenizer.eos_token_id],
            "labels":[-100]*len(prefix) + labels + [tokenizer.eos_token_id]}


def select_stage(metrics):
    def rank(name):
        m = metrics[name]
        acc = m['all']['correct']
        fmt = m['trace']['strict']
        joint = m['trace']['joint']
        return (fmt >= 270, acc if fmt >= 270 else joint, joint if fmt >= 270 else fmt, acc)
    return max(metrics, key=rank)


def run(kit):
    import baseline
    import torch
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from group_model import build_adapter, full_chunks, load_model, predict, save_adapter, sft_batch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("T56 requires one NVIDIA L4")
    root = drive_results()
    source = root/'checkpoints'/PARENT/'structure/step-0150'
    hashes = adapter_hashes(source)
    if hashes['adapter_model.safetensors'] != WEIGHTS:
        raise RuntimeError("T48 structural checkpoint hash mismatch")
    samples = (root/'evaluations/train'/PARENT/'completions.jsonl').read_bytes()
    if sha256(samples).hexdigest() != SAMPLES:
        raise RuntimeError("Unexpected training samples")
    if list((root/'configs').glob('*_C_sft-grpo-T56-fromT48-equations*/run.json')):
        raise FileExistsError("T56 already exists. Inspect saved progress before retrying.")
    cfg = allocate_run(root/'configs', 'C_sft-grpo','T56','T48',notebook_feature='equations')
    rid = cfg.name
    Path('/content/t56-run-id.txt').write_text(rid)
    checkpoints = root/'checkpoints'/rid
    logs = root/'logs'/rid
    logs.mkdir(parents=True, exist_ok=True)
    state = dict(run_id=rid, task='T56', owner='H.W.', parent=PARENT, checkpoint='structure/step-0150',
                 parent_hashes=hashes, sample_sha256=SAMPLES, base_revision=BASE_REVISION, seed=SEED,
                 gpu=torch.cuda.get_device_name(), prompt=PROMPT, metrics={}, settings={
                 'sft_epochs':2,'sft_lr':1.5e-5,'sft_batch':8,'max_demonstrations_per_type':100,
                 'grpo_steps':150,'grpo_lr':1e-5,'group_size':8,'temperature':1.0,'beta':0,
                 'max_tokens':128,'final_reward':0.9,'format_reward':0.1,'format_floor':270})
    def status(stage, **fields):
        state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(cfg/'run.json',state)
        print(rid, stage, {k:v for k,v in fields.items() if isinstance(v,(int,str))}, flush=True)

    class Progress(TrainerCallback):
        def __init__(self, stage, model, tokenizer):
            self.stage, self.model, self.tokenizer = stage, model, tokenizer
        def on_log(self, args, state, control, logs=None, **kwargs):
            with (root/'logs'/rid/(self.stage+'.jsonl')).open('a') as file:
                file.write(json.dumps(dict(step=state.global_step,**(logs or {})))+'\n')
        def on_step_end(self,args,state,control,**kwargs):
            if self.stage == 'grpo' and state.global_step in CHECKS:
                save_adapter(self.model,self.tokenizer,checkpoints/f'step-{state.global_step:04d}')
            if state.global_step % 25 == 0:
                status(self.stage, update=state.global_step)

    def evaluate(split, name, path):
        dst = root/'evaluations'/split/rid/name/'predictions.csv'
        status('evaluating '+split+' '+name)
        predict(SimpleNamespace(dtype='auto',kit=kit,adapter=path,split=split,prompt='standard',output=dst,
                                max_new_tokens=128),render_prompt=messages)
        m = audit_predictions(kit,split,dst)
        stats = defaultdict(Counter)
        traces = [json.loads(l) for l in dst.with_suffix('.jsonl').read_text().splitlines()]
        for r,t in zip(split_rows(kit,split),traces,strict=True):
            is_strict = strict_trace(t['completion'])
            ok = parse_answer(t['completion']) == int(r['answer'])
            for g in ('all',template_of(r['expression'])):
                stats[g].update(rows=1,strict=int(is_strict),joint=int(is_strict and ok),
                                correct=int(ok),capped=int(not t['finished']))
        m.update(trace=dict(stats['all']),trace_by_template={k:dict(stats[k]) for k in TEMPLATES})
        write_json(dst.with_name('metrics.json'),m)
        state['metrics'].setdefault(split,{})[name]=m
        status('scored '+split+' '+name, last_correct=m['all']['correct'],last_strict=m['trace']['strict'])
        return m

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    try:
        status('checking inputs')
        baseline.MODEL=snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision=BASE_REVISION,
                                         allow_patterns=['*.safetensors','*.json','merges.txt'])
        rows=read_rows(kit/'train.csv')
        ids=training_pool(rows,'standard')
        allow=set(ids)
        eligible={r['id']:r for r in rows if r['id'] in allow}
        if len(eligible)!=1500 or allow.intersection(r['id'] for r in split_rows(kit,'holdout')):
            raise ValueError('Unexpected training pool')
        selected,coverage=demonstrations(samples,eligible)
        write_json(cfg/'training_ids.json',ids)
        write_json(cfg/'demonstrations.json',selected)
        state.update(eligible_per_type=coverage, sft_examples=len(selected))
        settings=recipe('T48')
        evaluate('holdout','parent',source)
        release()

        set_seed(SEED)
        base,tok=load_model()
        model,count=build_adapter(base,settings,source)
        model.config.use_cache=False
        common=dict(common_args(),output_dir='/content/t56-trainer')
        data=[masked_example(tok,eligible[x['id']]['expression'],x['text']) for x in selected]
        trainer=Trainer(model=model,args=TrainingArguments(**common,num_train_epochs=2,
                        per_device_train_batch_size=8,learning_rate=1.5e-5,optim='adamw_torch',
                        remove_unused_columns=False),train_dataset=data,data_collator=partial(sft_batch,pad_id=tok.pad_token_id),
                        callbacks=[Progress('sft',model,tok)])
        status('sft',trainable_parameters=count)
        start=monotonic()
        trainer.train()
        state['sft_seconds']=monotonic()-start
        save_adapter(model,tok,checkpoints/'sft')
        del trainer, model, base,tok
        release()
        evaluate('holdout','sft',checkpoints/'sft')
        sft_val=evaluate('validation','sft',checkpoints/'sft')
        release()
        if sft_val['all']['correct'] >= 297:
            status('stopped at official reporting trigger')
            return
        set_seed(SEED)
        base,tok=load_model()
        model,count=build_adapter(base,settings,checkpoints/'sft')
        model.config.use_cache=False
        dataset=Dataset.from_list([dict(prompt=messages(r['expression']),answer=int(r['answer']),train_id=r['id'])
                                   for r in eligible.values()])
        def reward(completions, answer, train_id, **kwargs):
            texts=[c[0]['content'] for c in completions]
            values=[training_reward(t,a) for t,a in zip(texts,answer,strict=True)]
            with (logs/'groups.jsonl').open('a') as out:
                for i in range(0,len(values),8):
                    group=train_id[i:i+8]
                    if len(group)!=8 or len(set(group))!=1 or group[0] not in allow:
                        raise ValueError('Unexpected rollout IDs')
                    out.write(json.dumps(dict(id=group[0],rewards=values[i:i+8]))+'\n')
            return values
        args=GRPOConfig(**common,per_device_train_batch_size=16,gradient_accumulation_steps=4,
                        max_steps=150,num_generations=8,learning_rate=1e-5,lr_scheduler_type='linear',
                        optim='adamw_torch',temperature=1.0,top_p=1.0,top_k=None,beta=0,
                        max_prompt_length=256,max_completion_length=128,loss_type='bnpo',epsilon_high=0.28,
                        scale_rewards=True,mask_truncated_completions=False,num_iterations=1,use_vllm=False,
                        remove_unused_columns=False)
        start=monotonic()
        trainer=full_chunks(GRPOTrainer,SEED)(model=model,args=args,processing_class=tok,reward_funcs=reward,
                    train_dataset=dataset,callbacks=[Progress('grpo',model,tok)])
        status('grpo',update=0)
        trainer.train()
        if trainer.state.global_step!=150 or len((logs/'groups.jsonl').read_text().splitlines())!=1200:
            raise RuntimeError('Unexpected number of GRPO steps or groups')
        state['grpo_seconds']=monotonic()-start
        del trainer,model,base,tok
        release()
        candidates={}
        for step in CHECKS:
            name=f'step-{step:04d}'
            candidates[name]=evaluate('holdout',name,checkpoints/name)
            release()
        chosen=select_stage(candidates)
        state['selected']=chosen
        evaluate('validation',chosen,checkpoints/chosen)
        status('complete')
    except Exception as error:
        status('failed',error=repr(error))
        raise


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
