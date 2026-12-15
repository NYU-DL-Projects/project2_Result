"""Final-label feedback for competing, model-proposed two-digit continuations in written equations."""
import re

END_LINE = re.compile(r'^[^\n]*[+*/−×\-][^\n]*=[ \t]*-?([0-9]+)[ \t]*$',re.MULTILINE)

def sites(text,ids,digits):
    """Return adjacent digit positions in the last completed equation before FINAL."""
    work=text.split('FINAL:',1)[0]
    matches=list(END_LINE.finditer(work))
    if not matches:return []
    start,end=matches[-1].span(1)
    chars=[i for i,c in enumerate(text) if c in '0123456789']
    dec={token:str(i) for i,token in enumerate(digits)}
    pos=[i for i,x in enumerate(ids) if x in dec]
    if [text[i] for i in chars]!=[dec[ids[i]] for i in pos]:return []
    to_token=dict(zip(chars,pos))
    return [to_token[i] for i in range(start,end-1) if to_token[i+1]==to_token[i]+1 and to_token[i]<125]

def passed(records):
    return (len(records)>=4 and sum(r['no_previous_hit'] for r in records)>=2
            and sum(r['group']['paths'][0][1]!=r['group']['paths'][1][1] for r in records)>=2)
