"""Measure split coverage per question and per draw at matched temperatures and group sizes."""
from collections import Counter
import json
from linked_surface import written_chain
from reward import parse_answer, INVALID
from split_bonus import product_pair

SIZES = (8,16,32)
TEMPERATURES = {'ordinary':1.0,'hot':1.4}
SEEDS = (119,120,121,122)


def choose_prompt(sampling):
    def key(arm):
        result=sampling[arm]
        return (len(result['distinct_joint']), len(result['distinct_linked']),
                result['draws']['ones_pair'], result['draws']['exact'])
    return max(('second','first','either'),key=key)


def coverage(records, labels, size):
    if size not in SIZES:
        raise ValueError('Unexpected group size')
    groups={q:[] for q in labels}
    for row in records:
        if row['draw']<size:
            groups[row['expression']].append(row)
    counts=Counter()
    for q,group in groups.items():
        if sorted(r['draw'] for r in group)!=list(range(size)):
            raise ValueError('Incomplete group')
        bits=Counter()
        for r in group:
            value=parse_answer(r['completion'])
            right=value==labels[q]
            pair,ones=product_pair(q,r['completion'])
            linked=written_chain(q,r['completion'])
            bits.update(exact=right, pair=pair,ones_pair=ones,linked=linked,joint=right and linked,
                        invalid=value==INVALID,capped=not r['finished'])
        counts.update(bits)
        counts.update(draws=size,questions=1,questions_exact=bool(bits['exact']),questions_pair=bool(bits['pair']),
                      questions_ones_pair=bool(bits['ones_pair']),questions_linked=bool(bits['linked']),
                      questions_joint=bool(bits['joint']),differing_groups=0<bits['joint']<size)
    counts['joint_per_1000_draws']=1000*counts['joint']/counts['draws']
    return dict(counts)


def explore(sampling, labels, logs, generate_block, report):
    arm=choose_prompt(sampling)
    initial=[json.loads(l) for l in (logs/(arm+'.jsonl')).read_text().splitlines()]
    scores={}
    for temperature,value in TEMPERATURES.items():
        records=[]
        with (logs/('wide-'+temperature+'.jsonl')).open('x') as stream:
            for block,seed in enumerate(SEEDS):
                rows=initial if temperature=='ordinary' and block==0 else generate_block(arm,value,seed)
                if len(rows)!=len(labels)*8:
                    raise RuntimeError('Unexpected draw count')
                for r in rows:
                    r=dict(r,draw=8*block+r['draw'])
                    records.append(r)
                    stream.write(json.dumps(r)+'\n')
                stream.flush()
                report('expanded '+temperature,completed_draws_per_question=(block+1)*8)
        scores[temperature]={str(k):coverage(records,labels,k) for k in SIZES}
    return dict(prompt=arm,temperatures=TEMPERATURES,sizes=SIZES,seeds=SEEDS,metrics=scores,
                reused_ordinary_draws=len(initial),new_gpu_draws=7*8*len(labels))
