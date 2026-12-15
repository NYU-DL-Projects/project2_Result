"""Compare training-history baselines for unanimous final-answer groups."""
from collections import Counter
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import ranked_errors as matched
import soft_gate_pilot as pilot
from group_recipes import allocate_run, template_of
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import parse_answer

HISTORY = '12-06-05-13_D_grpo-reward-sampling-T68-fromT62-miss-rank'
HISTORY_SHA = '921e08efda2dd30ea1152b52256cac4ae576dda10cbc5a7363d0737b496f76b6'
PARENT_TASK = 'T62'
PARENT_RUN = '12-05-20-44_D_grpo-reward-sampling-T60-fromT56-capped-error'
SOURCE = 'capped/step-0075'
SOURCE_ARM = 'capped'
WEIGHT_SHA = '23e2c2ec91b72e7e0c6199303d5fea783b755ca661af8ea719ce6ce860bd1449'
CONTINUE_RANK = False
TRAIN_SEED = 73
STRENGTH = 0.5
ARMS = ('control', 'global', 'question')
TASK = 'T69'


def training_priors(records, labels):
    hits = {}
    seen = set()
    for record in records:
        q = record['expression']
        if q not in labels or q in seen or len(record['texts']) != pilot.G:
            raise ValueError('Unexpected expression or sample count in training history')
        seen.add(q)
        if template_of(q) == pilot.HARD:
            hits[q] = sum(parse_answer(text) == labels[q] for text in record['texts'])
    if seen != set(labels) or len(hits) != 250:
        raise ValueError('Incomplete training history')
    local = {q: (count+1)/(pilot.G+2) for q, count in hits.items()}
    pooled = (sum(hits.values())+1)/(len(hits)*pilot.G+2)
    return local, pooled


def adjustment(successes, count, probability):
    """Adjustment measured in the advantages actually used in the loss."""
    if not 0 <= successes <= count or count != pilot.G or not 0 < probability < 1:
        raise ValueError('Invalid training group or probability')
    if 0 < successes < count:
        return 0.0
    return STRENGTH * (float(successes == count) - probability)


def offsets_for(arm, local, pooled):
    if arm not in ARMS:
        raise ValueError('Unknown training arm')
    def offsets(expression, predictions, gold):
        base = (matched.wrong_final_offsets(expression, predictions, gold)
                if CONTINUE_RANK else [0.0] * len(predictions))
        if arm == 'control' or template_of(expression) != pilot.HARD:
            return base
        prior = local[expression] if arm == 'question' else pooled
        shift = adjustment(predictions.count(gold), len(predictions), prior)
        # The parent trainer applies its 0.25 group weight after this callback.
        return [value + shift/0.25 for value in base]
    return offsets


def select_endpoint(scores):
    def key(arm):
        return scores[arm]['all']['correct'], scores[arm]['templates'][pilot.HARD]['correct']
    total, target = key('parent')
    eligible = [arm for arm in ARMS if key(arm)[0] > total and key(arm)[1] >= target]
    return max(eligible, key=key, default='parent')


def run(kit):
    import baseline
    import torch
    from group_model import predict
    from huggingface_hub import snapshot_download

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != 'NVIDIA L4':
        raise RuntimeError('Select the existing L4')
    baseline.MODEL = snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision=pilot.BASE_REVISION, local_files_only=True)
    root = drive_results()
    configs = root/'configs'
    source = root/'checkpoints'/PARENT_RUN/SOURCE
    hashes = pilot.adapter_hashes(source)
    parent = json.loads((configs/PARENT_RUN/'run.json').read_bytes())
    history = json.loads((configs/HISTORY/'run.json').read_bytes())
    raw = (root/'logs'/HISTORY/'control.jsonl').read_bytes()
    prompt = parent['prompt']
    if (parent['stage'] != 'complete' or parent['fit'][SOURCE_ARM]['hashes'] != hashes
            or hashes['adapter_model.safetensors'] != WEIGHT_SHA or sha256(prompt.encode()).hexdigest() != matched.PROMPT_HASH
            or history['stage'] != 'complete' or history['train_seed'] == TRAIN_SEED
            or sha256(raw).hexdigest() != HISTORY_SHA):
        raise ValueError('Starting checkpoint, prompt or training history differs')
    selected = matched.questions(read_rows(kit/'train.csv'))
    labels = {row['expression']: int(row['answer']) for row in selected}
    local, pooled = training_priors([json.loads(line) for line in raw.splitlines()], labels)
    holdout = split_rows(kit, 'holdout')
    if set(labels) & {r['expression'] for r in holdout}:
        raise ValueError('Training and development overlap')
    feature = 'history-baseline'
    if any(configs.glob(f'*_D_grpo-reward-sampling-{TASK}-from{PARENT_TASK}-{feature}*/run.json')):
        raise FileExistsError('Inspect the existing history-baseline run before retrying')
    cfg = allocate_run(configs,'D_grpo-reward-sampling',TASK,PARENT_TASK,notebook_feature=feature)
    rid = cfg.name
    Path('/content/history-baseline-run-id.txt').write_text(rid)
    log = root/'logs'/rid
    log.mkdir(parents=True)
    write_json(cfg/'questions.json',dict(train=[r['id'] for r in selected],holdout=[r['id'] for r in holdout]))
    state = dict(run_id=rid,gpu=torch.cuda.get_device_name(),parent=PARENT_RUN,source=SOURCE,source_hashes=hashes,
                 base_revision=pilot.BASE_REVISION,prompt=prompt,steps_per_arm=matched.STEPS,train_seed=TRAIN_SEED,
                 selection_seed=matched.SELECTION_SEED,group_size=8,learning_rate=1e-5,beta=0,temperature=1.0,
                 max_new_tokens=128,strength=STRENGTH,loss_type='bnpo',history=HISTORY,history_log_hash=HISTORY_SHA,
                 pooled_probability=pooled,continue_rank=CONTINUE_RANK,
                 selected_template_counts=dict(Counter(template_of(q) for q in labels)),
                 fit={},metrics={'holdout':{},'validation':{}})

    def report(stage, **fields):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
        write_json(cfg/'run.json', state)
        print(rid,stage,fields,flush=True)

    def messages(expression, template=None):
        return [{'role':'user','content':prompt.format(expression=expression)}]

    def endpoint(arm):
        return source if arm == 'parent' else root/'checkpoints'/rid/arm/f'step-{matched.STEPS:04d}'

    def evaluate(split, arm):
        report(f'evaluating {split} {arm}')
        path = root/'evaluations'/split/rid/arm/'predictions.csv'
        predict(SimpleNamespace(kit=kit,split=split,adapter=endpoint(arm),dtype='auto',prompt='standard',
                                output=path,max_new_tokens=128),render_prompt=messages)
        state['metrics'][split][arm] = audit_predictions(kit,split,path)
        report(f'scored {split} {arm}')
        gc.collect()
        torch.cuda.empty_cache()

    try:
        evaluate('holdout','parent')
        for arm in ARMS:
            if hashes != pilot.adapter_hashes(source):
                raise RuntimeError('Starting checkpoint changed')
            def progress(stage, **fields):
                report(f'{arm} {stage}',**fields)
            progress('training',groups_generated=0)
            state['fit'][arm] = pilot.train(source,endpoint(arm),selected,log/f'{arm}.jsonl',progress,
                                           updates=matched.STEPS,render_prompt=messages,final_rewards=matched.shared_rewards,
                                           group_offsets=offsets_for(arm,local,pooled),train_seed=TRAIN_SEED)
            gc.collect()
            torch.cuda.empty_cache()
            evaluate('holdout',arm)
        state['selected'] = select_endpoint(state['metrics']['holdout'])
        if state['selected'] != 'parent':
            evaluate('validation',state['selected'])
        report('complete')
    except Exception as error:
        report('failed',error=repr(error))
        raise


if __name__ == '__main__':
    import sys
    run(Path(sys.argv[1]))
