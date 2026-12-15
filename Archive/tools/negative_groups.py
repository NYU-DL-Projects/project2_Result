"""Compare three policies for unsuccessful GRPO groups at a fixed endpoint."""
from collections import Counter
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import entropy_credit as credit
import miss_suppression as sign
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
TOKEN_POLICY = 'entropy'
TRAIN_SEED = 109
ARMS = sign.ARMS
TASK = 'T71'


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
    if TOKEN_POLICY not in ('uniform','random','entropy'):
        raise ValueError('Unknown inherited token policy')
    holdout = split_rows(kit, 'holdout')
    if set(labels) & {r['expression'] for r in holdout}:
        raise ValueError('Training and development overlap')
    feature = 'miss-suppression'
    if any(configs.glob(f'*_D_grpo-reward-sampling-{TASK}-from{PARENT_TASK}-{feature}*/run.json')):
        raise FileExistsError('Inspect the existing miss-suppression run before retrying')
    cfg = allocate_run(configs,'D_grpo-reward-sampling',TASK,PARENT_TASK,notebook_feature=feature)
    rid = cfg.name
    Path('/content/miss-suppression-run-id.txt').write_text(rid)
    log = root/'logs'/rid
    log.mkdir(parents=True)
    write_json(cfg/'questions.json',dict(train=[r['id'] for r in selected],holdout=[r['id'] for r in holdout]))
    state = dict(run_id=rid,gpu=torch.cuda.get_device_name(),parent=PARENT_RUN,source=SOURCE,source_hashes=hashes,
                 base_revision=pilot.BASE_REVISION,prompt=prompt,steps_per_arm=matched.STEPS,train_seed=TRAIN_SEED,
                 selection_seed=matched.SELECTION_SEED,group_size=8,learning_rate=1e-5,beta=0,temperature=1.0,
                 max_new_tokens=128,loss_type='bnpo',token_policy=TOKEN_POLICY,
                 token_fraction=credit.FRACTION,concentration=credit.CONCENTRATION,mask_seed=credit.RANDOM_SEED,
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
        positions = None
        if TOKEN_POLICY != 'uniform':
            positions = credit.position_trainer(TOKEN_POLICY, log / f'{arm}-tokens.jsonl')
        return sign.group_trainer(arm, labels, log / f'{arm}-advantages.jsonl', positions)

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
