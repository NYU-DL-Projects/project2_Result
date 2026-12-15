"""GRPO mistake ranks on the original model's final answer only."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import gc
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import soft_gate_pilot as pilot
from group_recipes import TEMPLATES, allocate_run, template_of, training_pool
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import INVALID

# The archived identifier retains its original T60 name. The registry calls this run T62.
PARENT = '12-05-20-44_D_grpo-reward-sampling-T60-fromT56-capped-error'
SOURCE = 'capped/step-0075'
WEIGHT_HASH = '23e2c2ec91b72e7e0c6199303d5fea783b755ca661af8ea719ce6ce860bd1449'
PROMPT_HASH = '40588699ac2095a7eab5f008cbc2404253c06f9f3456daabbfb8d2f7376d6090'
STEPS = 125
SELECTION_SEED = 6801
STRENGTH = 0.25


def wrong_final_offsets(expression, predictions, gold, strength=STRENGTH):
    """Transfer zero-sum credit between parsed misses only when the group includes a success."""
    offsets = [0.0] * len(predictions)
    if template_of(expression) != pilot.HARD or gold not in predictions:
        return offsets
    wrong = [(i, abs(pred - gold)) for i, pred in enumerate(predictions) if pred not in (gold, INVALID)]
    if len(wrong) < 2:
        return offsets
    for i, distance in wrong:
        better = sum(other < distance for _, other in wrong)
        worse = sum(other > distance for _, other in wrong)
        offsets[i] = strength * (worse - better) / (len(wrong) - 1)
    return offsets


def shared_rewards(expression, predictions, gold):
    if template_of(expression) == pilot.HARD and gold not in predictions:
        return [-1.0 if value == INVALID else -min(abs(value-gold),100)/100 for value in predictions]
    return [float(value == gold) for value in predictions]


def questions(rows):
    pool = set(training_pool(rows, 'standard'))
    by_template = {name: [] for name in TEMPLATES}
    for row in rows:
        if row['id'] in pool:
            by_template[template_of(row['expression'])].append(row)
    rng = Random(SELECTION_SEED)
    chosen = []
    for name, members in by_template.items():
        if len(members) != 250:
            raise ValueError(f'Training split changed for {name}')
        chosen.extend(rng.sample(sorted(members, key=lambda r:r['expression']), 250 if name==pilot.HARD else 50))
    rng.shuffle(chosen)
    if len({r['expression'] for r in chosen}) != STEPS*4:
        raise ValueError('Repeated or missing expression')
    return chosen


def select_endpoint(scores):
    parent = scores['parent']
    def pair(a):
        return (scores[a]['all']['correct'],scores[a]['templates'][pilot.HARD]['correct'])
    eligible = [a for a in ('control','rank') if pair(a)[0] > parent['all']['correct']
                and pair(a)[1] >= parent['templates'][pilot.HARD]['correct']]
    return max(eligible, key=pair) if eligible else 'parent'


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
    source = root/'checkpoints'/PARENT/SOURCE
    hashes = pilot.adapter_hashes(source)
    parent = json.loads((configs/PARENT/'run.json').read_bytes())
    prompt = parent['prompt']
    if (parent['stage'] != 'complete' or parent['fit']['capped']['hashes'] != hashes
            or hashes['adapter_model.safetensors'] != WEIGHT_HASH or sha256(prompt.encode()).hexdigest()!=PROMPT_HASH):
        raise ValueError('Parent checkpoint or prompt differs')
    selected = questions(read_rows(kit/'train.csv'))
    hold = split_rows(kit,'holdout')
    if {r['expression'] for r in selected} & {r['expression'] for r in hold}:
        raise ValueError('Development questions present in training')
    if any(configs.glob('*_D_grpo-reward-sampling-T68-fromT62-miss-rank*/run.json')):
        raise FileExistsError('Inspect the existing T68 run before retrying')
    cfg = allocate_run(configs,'D_grpo-reward-sampling','T68','T62',notebook_feature='miss-rank')
    rid = cfg.name
    Path('/content/t68-run-id.txt').write_text(rid)
    log = root/'logs'/rid
    log.mkdir(parents=True)
    write_json(cfg/'questions.json',dict(train=[r['id'] for r in selected],holdout=[r['id'] for r in hold]))
    state = dict(run_id=rid,gpu=torch.cuda.get_device_name(),parent=PARENT,source=SOURCE,source_hashes=hashes,
                 base_revision=pilot.BASE_REVISION,prompt=prompt,steps_per_arm=STEPS,train_seed=42,
                 selection_seed=SELECTION_SEED,group_size=8,learning_rate=1e-5,beta=0,temperature=1.0,
                 max_new_tokens=128,rank_strength=STRENGTH,loss_type='bnpo',
                 selected_template_counts=dict(Counter(template_of(r['expression']) for r in selected)),
                 fit={},metrics={'holdout':{},'validation':{}})

    def report(stage, **fields):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
        write_json(cfg/'run.json',state)
        print(rid,stage,fields,flush=True)

    def messages(expr, template=None):
        return [{'role':'user','content':prompt.format(expression=expr)}]

    def endpoint(arm):
        return source if arm=='parent' else root/'checkpoints'/rid/arm/f'step-{STEPS:04d}'

    def evaluate(split,arm):
        report(f'evaluating {split} {arm}')
        path = root/'evaluations'/split/rid/arm/'predictions.csv'
        predict(SimpleNamespace(kit=kit,split=split,adapter=endpoint(arm),dtype='auto',prompt='standard',
                                output=path,max_new_tokens=128),render_prompt=messages)
        state['metrics'][split][arm]=audit_predictions(kit,split,path)
        report(f'scored {split} {arm}')
        gc.collect()
        torch.cuda.empty_cache()

    try:
        evaluate('holdout','parent')
        for arm in ('control','rank'):
            if hashes!=pilot.adapter_hashes(source):
                raise RuntimeError('Starting checkpoint changed')
            def progress(stage, **fields):
                report(f'{arm} {stage}',**fields)
            progress('training',groups_generated=0)
            state['fit'][arm]=pilot.train(source,endpoint(arm),selected,log/f'{arm}.jsonl',progress,
                                         updates=STEPS,render_prompt=messages,final_rewards=shared_rewards,
                                         group_offsets=wrong_final_offsets if arm=='rank' else None)
            gc.collect()
            torch.cuda.empty_cache()
            evaluate('holdout',arm)
        state['selected']=select_endpoint(state['metrics']['holdout'])
        if state['selected']!='parent':
            evaluate('validation', state['selected'])
        report('complete')
    except Exception as error:
        report('failed',error=repr(error))
        raise


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
