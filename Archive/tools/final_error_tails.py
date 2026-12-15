"""Compare shaped final-answer penalties on all-wrong training groups."""
from collections import Counter
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import entropy_credit as credit
import miss_suppression as sign
import working_entropy as work
import group_temperature as temp
import mode_credit as rivals
import tail_rewards as tails
from reward import INVALID
import ranked_errors as matched
import soft_gate_pilot as pilot
from group_recipes import allocate_run, template_of
from group_workflow import audit_predictions, drive_results, read_rows, split_rows, write_json
from reward import parse_answer

PARENT_TASK = 'T70'
PARENT_RUN = '12-06-06-05_D_grpo-reward-sampling-T70-fromT62-token-entropy'
SOURCE = 'entropy/step-0125'
SOURCE_ARM = 'entropy'
WEIGHT_SHA = 'b84bd95b0bab423cb845d8e99b1afc354bba86329490e5ae96fd257893b46038'
TRAJECTORY_SHA = '6801a2b77e44764d048cbfd066b19fd3e0f0d2bed07a634b636f917aba37366b'
TOKEN_POLICY = 'global20'
FAILED_GROUP_POLICY = 'control'
ROLLOUT_POLICY = 'ordinary'
RIVAL_POLICY = 'ordinary'
TRAIN_SEED = 181
ARMS = tails.ARMS
TASK = 'T75'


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
    prompt = parent['prompt']
    if (parent['stage'] != 'complete' or parent['fit'][SOURCE_ARM]['hashes'] != hashes
            or hashes['adapter_model.safetensors'] != WEIGHT_SHA or sha256(prompt.encode()).hexdigest() != matched.PROMPT_HASH):
        raise ValueError('Starting checkpoint or inference prompt differs')
    selected = matched.questions(read_rows(kit/'train.csv'))
    labels = {row['expression']: int(row['answer']) for row in selected}
    if FAILED_GROUP_POLICY not in sign.ARMS:
        raise ValueError('Unknown inherited all-wrong group update')
    if TOKEN_POLICY not in work.POLICIES:
        raise ValueError('Unknown inherited token weighting')
    prior_log = root / 'logs' / PARENT_RUN / f'{SOURCE_ARM}.jsonl'
    prior_bytes = prior_log.read_bytes()
    if sha256(prior_bytes).hexdigest() != TRAJECTORY_SHA:
        raise ValueError('Prior training draws do not match the registered trajectory')
    prior_records = [json.loads(line) for line in prior_bytes.splitlines()]
    hits = temp.prior_hits(prior_records, labels, lambda q: template_of(q) == pilot.HARD, parse_answer)
    schedule, heated = temp.make_schedule(labels, hits, TRAIN_SEED)
    indexed = {row['expression']:row for row in selected}
    ordered = [indexed[q] for batch in schedule for q in batch]
    holdout = split_rows(kit, 'holdout')
    if set(labels) & {r['expression'] for r in holdout}:
        raise ValueError('Training and development overlap')
    feature = 'final-error-tails'
    if any(configs.glob(f'*_D_grpo-reward-sampling-{TASK}-from{PARENT_TASK}-{feature}*/run.json')):
        raise FileExistsError('Inspect the existing final-error-tails run before retrying')
    cfg = allocate_run(configs,'D_grpo-reward-sampling',TASK,PARENT_TASK,notebook_feature=feature)
    rid = cfg.name
    Path('/content/final-error-tails-run-id.txt').write_text(rid)
    log = root/'logs'/rid
    log.mkdir(parents=True)
    write_json(cfg/'questions.json',dict(train=[r['id'] for r in selected],holdout=[r['id'] for r in holdout]))
    assignments = dict(schedule=schedule, prior_hits=hits, heated={k:sorted(v) for k,v in heated.items()})
    write_json(cfg/'temperature-assignment.json', assignments)
    state = dict(run_id=rid,gpu=torch.cuda.get_device_name(),parent=PARENT_RUN,source=SOURCE,source_hashes=hashes,
                 base_revision=pilot.BASE_REVISION,prompt=prompt,steps_per_arm=matched.STEPS,train_seed=TRAIN_SEED,
                 selection_seed=matched.SELECTION_SEED,group_size=8,learning_rate=1e-5,beta=0,temperature=1.0,
                 max_new_tokens=128,loss_type='bnpo',failed_group_policy=FAILED_GROUP_POLICY,
                 token_policy=TOKEN_POLICY,concentration=credit.CONCENTRATION,prior_trajectory_sha=TRAJECTORY_SHA,
                 hot_temperature=temp.HOT_TEMP,hot_count=temp.HOT_COUNT,rollout_policy=ROLLOUT_POLICY,
                 rival_fraction=rivals.FRACTION,rival_shuffle_seed=rivals.SEED,rival_policy=RIVAL_POLICY,
                 all_wrong_rewards=list(ARMS),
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

    def trainer_for(arm):
        positions = credit.position_trainer(TOKEN_POLICY, log / f'{arm}-tokens.jsonl',choose_weights=work.weights_for)
        centered = sign.group_trainer(FAILED_GROUP_POLICY, labels, log / f'{arm}-advantages.jsonl', positions)
        adjust = rivals.rival_trainer(RIVAL_POLICY, labels, log / f'{arm}-modes.jsonl')
        temperatures = temp.scheduled_temperature(ROLLOUT_POLICY, schedule, heated[ROLLOUT_POLICY], log / f'{arm}-temperature.jsonl')
        return lambda base: temperatures(adjust(centered(base)))

    try:
        evaluate('holdout','parent')
        for arm in ARMS:
            if hashes != pilot.adapter_hashes(source):
                raise RuntimeError('Starting checkpoint changed')
            def progress(stage, **fields):
                report(f'{arm} {stage}',**fields)
            def shape(expression, predictions, label):
                return tails.final_rewards(predictions, label, INVALID, is_target=template_of(expression)==pilot.HARD, mode=arm)
            progress('training',groups_generated=0)
            state['fit'][arm] = pilot.train(source,endpoint(arm),ordered,log/f'{arm}.jsonl',progress,
                                           updates=matched.STEPS,render_prompt=messages,final_rewards=shape,
                                           train_seed=TRAIN_SEED,trainer_wrapper=trainer_for(arm))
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
