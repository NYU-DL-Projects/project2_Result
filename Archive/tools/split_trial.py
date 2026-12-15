"""Frozen training-only experiment on which original factor a verbal instruction asks to split."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
from split_bonus import BONUSES, compare_groups, product_pair
import json
from pathlib import Path
import re

from group_recipes import allocate_run, template_of, training_pool
from group_workflow import drive_results, read_rows, split_rows, write_json
from reward import parse_answer, INVALID
from linked_surface import written_chain
from chained_equations import RELAXED
from soft_gate_pilot import BASE_REVISION, HARD, adapter_hashes

PARENT = '12-06-04-41_D_grpo-reward-sampling-T67-fromT66-error-groups'
ARM = 'distance'
SOURCE = 'distance/step-0060'
WEIGHT = 'c5346ddc5b3f274c9e7cdbfece6fcf96ca13b9083a31e63a41f42fe5e12cd2ea'
T66 = '12-06-04-19_D_grpo-reward-sampling-T66-fromT64-soft-pilot-worked-bonus'
TASK = 'T76'
MIN_JOINT = 50
DRAWS = 8
SEED = 119
PROMPTS = {
    'second': RELAXED,
    'first': RELAXED.replace('split the second number','split the first number'),
    'either': RELAXED.replace('split the second number','choose either number and split it'),
}


def eligible_questions(rows, exclusions):
    allowed = set(training_pool(rows,'standard')) - set(exclusions)
    chosen=sorted((r for r in rows if r['id'] in allowed and template_of(r['expression'])==HARD),
                  key=lambda row:row['expression'])
    if len(exclusions)!=63 or len({r['expression'] for r in chosen})!=len(chosen) or len(chosen)!=248:
        raise ValueError('Eligible training pool changed')
    return chosen


def assess(records, labels):
    counters = Counter()
    joint = set()
    correct = set()
    linked = set()
    by_size = defaultdict(Counter)
    seen = set()
    for row in records:
        expr,draw,text = row['expression'],row['draw'],row['completion']
        if (expr,draw) in seen or expr not in labels or draw not in range(DRAWS):
            raise ValueError('Duplicate or unexpected draw')
        seen.add((expr,draw))
        prediction=parse_answer(text)
        exact = prediction==labels[expr]
        strategy=written_chain(expr,text,require_ones_digit=True)
        broader=written_chain(expr,text,require_ones_digit=False)
        pair, ones = product_pair(expr,text)
        if exact:correct.add(expr)
        if strategy:linked.add(expr)
        if strategy and exact:joint.add(expr)
        counters.update(draws=1,pair=pair,ones_pair=ones,ones_pair_exact=ones and exact,exact=exact,linked_without_ones_requirement=broader,linked=strategy,joint=strategy and exact,
                        invalid=prediction==INVALID,capped=not row['finished'])
        factors=re.findall(r'\d+',expr)[:2]
        size=('factor below 20' if any(f[0]=='1' for f in factors)
              else 'both at least 50' if all(f[0] in '56789' for f in factors) else 'other')
        by_size[size].update(draws=1,exact=exact,linked=strategy,joint=strategy and exact)
    if len(seen)!=len(labels)*DRAWS:raise ValueError('Missing draws')
    return dict(draws=dict(counters),distinct_correct=sorted(correct),distinct_linked=sorted(linked),
                distinct_joint=sorted(joint),by_factor_size=by_size)


def select(metrics):
    # Retain the original when it qualifies and neither alternative improves its joint coverage.
    eligible=[k for k in PROMPTS if len(metrics[k]['distinct_joint'])>=MIN_JOINT and
              20*(metrics['second']['draws']['exact']-metrics[k]['draws']['exact'])<=metrics['second']['draws']['draws']]
    return max(eligible,key=lambda k:(len(metrics[k]['distinct_joint']),metrics[k]['draws']['exact']),default=None)


def run_grpo(kit, root, cfg, state, report, source, exclusions):
    from error_groups import choose_questions, distance_reward
    import gc
    import torch
    from types import SimpleNamespace
    from group_model import predict
    from group_workflow import audit_predictions
    from soft_gate_pilot import train
    from split_bonus import BONUSES, trainer

    run_id = state['run_id']
    prompt = PROMPTS[state['selected_prompt']]
    rows = choose_questions(read_rows(kit/'train.csv'), set(exclusions))
    labels = {r['expression']: int(r['answer']) for r in rows}
    ids = json.loads((cfg/'questions.json').read_bytes())
    ids['grpo'] = [r['id'] for r in rows]
    write_json(cfg/'questions.json', ids)
    log = root/'logs'/run_id
    log.mkdir(parents=True, exist_ok=False)

    def messages(expression, template=None):
        return [{'role':'user', 'content':prompt.format(expression=expression)}]

    def checkpoint(arm):
        return source if arm == 'parent' else root/'checkpoints'/run_id/arm/'step-0060'

    def evaluate(split, arm):
        report('evaluating '+split+' '+arm)
        out = root/'evaluations'/split/run_id/arm/'predictions.csv'
        predict(SimpleNamespace(kit=kit, split=split, adapter=checkpoint(arm), dtype='auto',
                                prompt='standard', output=out, max_new_tokens=128), render_prompt=messages)
        score = audit_predictions(kit, split, out)
        predictions = [json.loads(line) for line in out.with_suffix('.jsonl').read_text().splitlines()]
        score['correct_linked_target'] = sum(
            pred['prediction'] == int(r['answer']) and written_chain(r['expression'],pred['completion'])
            for r,pred in zip(split_rows(kit,split), predictions,strict=True) if template_of(r['expression']) == HARD)
        state['metrics'][split][arm] = score
        report('scored '+split+' '+arm)
        gc.collect()
        torch.cuda.empty_cache()

    evaluate('holdout','parent')
    for arm in BONUSES:
        if adapter_hashes(source) != state['source_hashes']:
            raise RuntimeError('Parent weights changed')
        def update(stage, **fields):
            report(arm+' '+stage, **fields)
        update('training',groups_generated=0)
        state['fit'][arm] = train(source,checkpoint(arm),rows,log/(arm+'.jsonl'),update,
                  updates=60,group_rewards=distance_reward,render_prompt=messages,train_seed=211,
                  trainer_wrapper=trainer(arm,labels,log/(arm+'-bonus.jsonl')))
        gc.collect()
        torch.cuda.empty_cache()
        evaluate('holdout',arm)
    by_arm = state['metrics']['holdout']
    def score(arm):
        s=by_arm[arm]
        return s['all']['correct'],s['templates'][HARD]['correct'],s['correct_linked_target']
    baseline=score('parent')
    eligible=[arm for arm in BONUSES if score(arm)[0] > baseline[0] and score(arm)[1] >= baseline[1]]
    state['selected']=max(eligible,key=score,default='parent')
    if state['selected']!='parent':
        evaluate('validation',state['selected'])


def run(kit):
    import torch
    import baseline
    from group_model import completion_length,load_model
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import GenerationConfig,set_seed

    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!='NVIDIA L4':
        raise RuntimeError('Expected the existing L4')
    root=drive_results();configs=root/'configs'
    config=json.loads((configs/PARENT/'run.json').read_bytes())
    path=root/'checkpoints'/PARENT/SOURCE
    hashes=adapter_hashes(path)
    if config['stage']!='complete' or config['fit'][ARM]['hashes']!=hashes or hashes['adapter_model.safetensors']!=WEIGHT:
        raise RuntimeError('Unexpected T67 checkpoint')
    exclusions=json.loads((configs/T66/'questions.json').read_bytes())['excluded']
    chosen=eligible_questions(read_rows(kit/'train.csv'),exclusions)
    expressions=[r['expression'] for r in chosen]
    labels={r['expression']:int(r['answer']) for r in chosen}
    if set(expressions)&{r['expression'] for r in split_rows(kit,'holdout')}:
        raise ValueError('Holdout overlap')
    if PROMPTS['second'].format(expression='73 * 78 - 70') != __import__('soft_gate_pilot').messages('73 * 78 - 70')[0]['content']:
        raise ValueError('Original prompt differs from parent')
    if len(set(PROMPTS.values()))!=3 or any(p.count('{expression}')!=1 for p in PROMPTS.values()):
        raise ValueError('Prompt construction failed')
    if any(configs.glob(f'*_D_grpo-reward-sampling-{TASK}-fromT67-split-bonus*/run.json')):
        raise FileExistsError('Inspect existing split-bonus results before retrying')
    dst=allocate_run(configs,'D_grpo-reward-sampling',TASK,'T67',notebook_feature='split-bonus')
    rid=dst.name;Path('/content/split-bonus-id.txt').write_text(rid)
    logs=root/'evaluations/train'/rid;logs.mkdir(parents=True,exist_ok=False)
    write_json(dst/'questions.json',dict(train=[r['id'] for r in chosen],excluded=sorted(exclusions)))
    state=dict(run_id=rid,parent=PARENT,source=SOURCE,source_hashes=hashes,base_revision=BASE_REVISION,
               prompts=PROMPTS,seed=SEED,draws=DRAWS,temperature=1.0,max_new_tokens=128,joint_gate=MIN_JOINT,
               accuracy_margin=0.05,gpu=torch.cuda.get_device_name(), sampling={}, bonus_comparison={},
               bonuses=BONUSES, steps_per_arm=60, train_seed=211, selection_seed=6701, selected='parent', fit={},
               learning_rate=1e-5, beta=0, metrics={'holdout':{},'validation':{}})
    def progress(stage,**kw):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**kw)
        write_json(dst/'run.json',state);print(rid,stage,kw,flush=True)
    try:
        progress('loading frozen model')
        baseline.MODEL=snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision=BASE_REVISION,local_files_only=True)
        base,tok=load_model();tok.padding_side='left'
        model=PeftModel.from_pretrained(base,str(path),is_trainable=False).eval()
        model.requires_grad_(False)
        if any(p.requires_grad for p in model.parameters()):raise ValueError('Adapter is trainable')
        ends=model.generation_config.eos_token_id
        eos=set(ends if isinstance(ends,list) else [ends])
        gen=GenerationConfig(max_new_tokens=128,do_sample=True,num_return_sequences=DRAWS,temperature=1.0,
                             top_p=1.0,top_k=None,repetition_penalty=1.0,eos_token_id=ends,pad_token_id=tok.pad_token_id)
        def generate_block(arm,temperature,seed):
            prompt=PROMPTS[arm]
            set_seed(seed)
            gen.temperature=temperature
            rows=[]
            for start in range(0,len(expressions),8):
                batch=expressions[start:start+8]
                chats=[[{'role':'user','content':prompt.format(expression=e)}] for e in batch]
                rendered=[tok.apply_chat_template(c,tokenize=False,add_generation_prompt=True) for c in chats]
                inputs=tok(rendered,return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
                with torch.inference_mode():
                    ids=model.generate(**inputs,generation_config=gen,use_cache=True)[:,inputs['input_ids'].shape[1]:]
                all_ids=ids.tolist()
                for pos,(tokens,text) in enumerate(zip(all_ids,tok.batch_decode(all_ids,skip_special_tokens=True),strict=True)):
                    length,finished=completion_length(tokens,eos)
                    row=dict(expression=batch[pos//DRAWS],draw=pos%DRAWS,completion=text,tokens=length,finished=finished)
                    rows.append(row)

                if start%48==0:progress('sampling '+arm,completed_expressions=start+len(batch),sampling_seed=seed,sampling_temperature=temperature)
            return rows

        for arm in PROMPTS:
            rows=generate_block(arm,1.0,SEED)
            with (logs/(arm+'.jsonl')).open('x') as stream:
                for row in rows:stream.write(json.dumps(row)+'\n')
            state['sampling'][arm]=assess(rows,labels)
            state['bonus_comparison'][arm]=compare_groups(rows,labels)
            progress('scored '+arm)
        if adapter_hashes(path)!=hashes:raise ValueError('Frozen weights changed')
        state['selected_prompt']=select(state['sampling'])
        if state['selected_prompt'] is None:
            from split_exploration import explore
            state['wide_sampling']=explore(state['sampling'],labels,logs,generate_block,progress)
            if adapter_hashes(path)!=hashes:raise ValueError('Frozen weights changed during expanded sampling')
        del model, base, tok
        gc.collect()
        torch.cuda.empty_cache()
        if state['selected_prompt'] is not None:
            progress('training gate passed')
            run_grpo(kit,root,dst,state,progress,path,exclusions)
            state['outcome']='matched_training_complete'
        else:
            state['outcome']='support_gate_unmet'
        progress('complete')
    except Exception as err:
        progress('failed',error=repr(err));raise

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
