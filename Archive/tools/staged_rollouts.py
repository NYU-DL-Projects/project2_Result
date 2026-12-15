"""Frozen training-only comparison of all-at-once versus staged requests for self-written products."""
from datetime import datetime, timezone
from pathlib import Path
import json
from group_workflow import drive_results,read_rows,split_rows,write_json
from group_recipes import allocate_run
from soft_gate_pilot import adapter_hashes,BASE_REVISION
from split_trial import PARENT,SOURCE,ARM,WEIGHT,T66,eligible_questions,assess
from split_bonus import compare_groups

TASK="Q21"
STAGES=(
    "First, write a multiplication equation for the first factor times the tens part of the second factor.",
    "Next, write a multiplication equation for the same first factor times the ones part of the second factor.",
    "Then write the addition equation that combines the two partial products you wrote.",
    "Finally, use the combined product to do the subtraction in the original expression. Write the subtraction equation and finish with FINAL: followed by your integer answer on a separate line.",
)
SEED=119
LIMITS=(32,32,24,40)
DRAW_COUNT=8

def conversation(expression, previous, mode):
    base="Calculate "+expression+". Use standard order of operations."
    if mode=="onepass":
        if previous:raise ValueError('Single-pass prompt takes no previous response')
        return [dict(role='user',content=base+' Return all of the requested steps in one answer.\n'+'\n'.join(STAGES))]
    if mode!="staged" or len(previous)>=len(STAGES):
        raise ValueError('Unexpected stage')
    messages=[dict(role='user', content=base+' Respond only to the step requested in each message.\n'+STAGES[0])]
    for i,raw in enumerate(previous):
        messages.extend([dict(role='assistant',content=raw),dict(role='user',content=STAGES[i+1])])
    return messages


def collection_gate(sampling, threshold=30):
    onepass = set(sampling['onepass']['distinct_joint'])
    staged = set(sampling['staged']['distinct_joint'])
    union = sorted(onepass | staged)
    return dict(threshold=threshold, distinct=len(union), expressions=union, overlap=len(onepass & staged),
                onepass=len(onepass), staged=len(staged), passed=len(union) >= threshold)


def run(kit):
    from group_model import completion_length,load_model
    import torch,baseline
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import GenerationConfig,set_seed
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!='NVIDIA L4':raise RuntimeError('Select the existing L4')
    root=drive_results();configs=root/'configs'
    path=root/'checkpoints'/PARENT/SOURCE;hashes=adapter_hashes(path)
    if hashes!=json.loads((configs/PARENT/'run.json').read_bytes())['fit'][ARM]['hashes'] or hashes['adapter_model.safetensors']!=WEIGHT:
        raise ValueError('Unexpected parent adapter')
    trials=list(configs.glob('*_D_grpo-reward-sampling-T76-fromT67-split-bonus*/run.json'))
    if len(trials)!=1:raise ValueError('Cannot establish the pre-registered reason for this follow-up')
    earlier=json.loads(trials[0].read_bytes())
    if earlier['stage']!='complete' or earlier['outcome']!='support_gate_unmet' or earlier['source_hashes']!=hashes:
        raise RuntimeError('Run only after verified insufficient one-pass support')
    if any(configs.glob('*_D_grpo-reward-sampling-Q21-fromT67-staged-split*/run.json')):raise FileExistsError('Existing Q21 run')
    ex=json.loads((configs/T66/'questions.json').read_bytes())['excluded']
    rows=eligible_questions(read_rows(kit/'train.csv'),ex);qs=[r['expression'] for r in rows];gold={r['expression']:int(r['answer']) for r in rows}
    assert len(qs)==248 and not set(qs)&{r['expression'] for split in ('holdout','validation') for r in split_rows(kit,split)}
    if [r['id'] for r in rows]!=json.loads((trials[0].parent/'questions.json').read_bytes())['train']:raise ValueError('Questions differ')
    dst=allocate_run(configs,'D_grpo-reward-sampling',TASK,'T67',notebook_feature='staged-split')
    rid=dst.name;Path('/content/staged-split-id.txt').write_text(rid);logs=root/'evaluations/train'/rid;logs.mkdir(parents=True,exist_ok=False)
    write_json(dst/'questions.json',dict(train=[r['id'] for r in rows],excluded=sorted(ex)))
    state=dict(run_id=rid,stage='initializing',gpu=torch.cuda.get_device_name(),parent=PARENT,source=SOURCE,source_hashes=hashes,
               previous=earlier['run_id'],base_revision=BASE_REVISION,seed=SEED,draws=DRAW_COUNT,temperature=1.0,
               max_new_tokens=128,limits=LIMITS,stage_instructions=STAGES,reference_prompt='second',sampling={},bonus_comparison={},
               outcome='frozen_sampling',selected='parent',metrics={'holdout':{},'validation':{}},fit={})
    def report(stage,**details):
        state.update(stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**details);write_json(dst/'run.json',state);print(rid,stage,details,flush=True)
    try:
        report('loading frozen adapter')
        baseline.MODEL=snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',revision=BASE_REVISION,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
        base,tok=load_model();tok.padding_side='left';model=PeftModel.from_pretrained(base,str(path),is_trainable=False).eval();model.requires_grad_(False)
        ends=model.generation_config.eos_token_id;eos=set(ends if isinstance(ends,list) else [ends])
        def generate(chats,limit,returns):
            rendered=[tok.apply_chat_template(c,tokenize=False,add_generation_prompt=True) for c in chats]
            x=tok(rendered,return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
            config=GenerationConfig(max_new_tokens=limit,do_sample=True,num_return_sequences=returns,temperature=1.0,
                                    top_p=1.,top_k=None,repetition_penalty=1.,eos_token_id=ends,pad_token_id=tok.pad_token_id)
            with torch.inference_mode():ids=model.generate(**x,generation_config=config,use_cache=True)[:,x.input_ids.shape[1]:]
            raw=tok.batch_decode(ids,skip_special_tokens=True)
            return [(txt,*completion_length(tokens,eos)) for txt,tokens in zip(raw,ids.tolist(),strict=True)]

        for mode in ('onepass','staged'):
            set_seed(SEED);records=[]
            with (logs/(mode+'.jsonl')).open('x') as stream:
                for start in range(0,len(qs),8):
                    expressions=qs[start:start+8];expanded=[q for q in expressions for _ in range(DRAW_COUNT)]
                    limits=(128,) if mode=='onepass' else LIMITS
                    stages=[[] for _ in expanded];lengths=[[] for _ in expanded];stops=[[] for _ in expanded]
                    for turn,limit in enumerate(limits):
                        if turn==0:
                            chats=[conversation(q,[],mode) for q in expressions];returns=DRAW_COUNT
                        else:
                            chats=[conversation(q,past,mode) for q,past in zip(expanded,stages,strict=True)];returns=1
                        for i,(raw,size,ended) in enumerate(generate(chats,limit,returns)):
                            stages[i].append(raw);lengths[i].append(size);stops[i].append(ended)
                    for i,q in enumerate(expanded):
                        text='\n'.join(stages[i])
                        record=dict(expression=q,draw=i%DRAW_COUNT,completion=text,tokens=sum(lengths[i]),finished=all(stops[i]),
                                    messages=stages[i],stage_tokens=lengths[i],stage_finished=stops[i])
                        records.append(record);stream.write(json.dumps(record)+'\n')
                    stream.flush()
                    if start%48==0:report('sampling '+mode,completed_expressions=start+len(expressions))
            state['sampling'][mode]=assess(records,gold);state['bonus_comparison'][mode]=compare_groups(records,gold)
            report('scored '+mode)
        if adapter_hashes(path)!=hashes:raise RuntimeError('Parent changed')
        report('complete', gate=collection_gate(state['sampling']))
    except Exception as err:
        report('failed',error=repr(err));raise

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
