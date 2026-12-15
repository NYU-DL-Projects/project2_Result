"""Explore result digits only after the third and fourth emitted equals tokens."""
import math
import torch
from mixed_opening import MixedOpening


class ResultDigits(MixedOpening):
    def __init__(self,*args,digit_temperature=1.7,**kwargs):
        super().__init__(*args,**kwargs)
        if not math.isfinite(digit_temperature) or digit_temperature <= 0:
            raise ValueError("Digit temperature must be positive and finite")
        self.digit_temperature=digit_temperature
        ids = [self.tokenizer.encode(str(i),add_special_tokens=False) for i in range(10)]
        if not all(len(t)==1 and self.tokenizer.decode(t)==str(i) for i,t in enumerate(ids)):
            raise ValueError("Expected ten standalone digit tokens")
        self.digit_ids = [t[0] for t in ids]

    def window_mask(self, windows, digits):
        # Only an equals sign, one standalone space and up to six contiguous emitted digits
        # can activate the change. This leaves T89's punctuation decisions untouched.
        n = windows.shape[-1]
        is_digit=torch.isin(windows,digits)
        idx=torch.arange(n,device=windows.device)
        last=torch.where(is_digit,-1,idx).amax(-1)
        previous=windows.gather(-1,(last-1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
        last_id=windows.gather(-1,last.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return ((last>=1) & (last_id==self.tokens[" "])
                & ((previous==self.tokens["="]) | (previous==self.tokens[" ="])))

    def conditional_logits(self, raw):
        # Keep logsumexp over digit tokens fixed, so each non-digit keeps its original probability.
        scaled=raw/self.digit_temperature
        return scaled + (raw.logsumexp(-1,keepdim=True) - scaled.logsumexp(-1,keepdim=True))

    def processor(self,enabled,width,input_ids,scores):
        ordinary=super().processor(enabled,width,input_ids,scores)
        ids=input_ids[:,width:]
        if ids.shape[1]<2:
            return ordinary
        digits=torch.tensor(self.digit_ids,device=scores.device)
        window=ids[:,-8:]
        equal_count=(ids.eq(self.tokens["="]) | ids.eq(self.tokens[" ="])).sum(1)
        mask=self.window_mask(window,digits) & (equal_count>=3) & (equal_count<=4)
        rows=torch.arange(len(scores),device=scores.device)
        # Two ordinary and two warmer samples in each of the guided/native halves.
        mask &= torch.as_tensor(enabled,device=scores.device) & ((rows%4)>=2)
        raw=ordinary[:,digits].float()
        new=self.conditional_logits(raw)
        if mask.any():
            old = raw[mask].softmax(-1)
            warm = new[mask].softmax(-1)
            rec = self.audit.setdefault("later_digits",dict(events=0,sum_total_variation=0.,visible_events=0))
            variation = (old-warm).abs().sum(-1)/2
            rec["events"] += int(mask.sum())
            rec["sum_total_variation"] += float(variation.sum())
            rec["visible_events"] += int((variation>=.10).sum())
        out=ordinary.clone()
        out[:,digits]=torch.where(mask[:,None],new,raw).to(out.dtype)
        return out

    def logps(self,logits,tokens,ordinary,enabled):
        base=super().logps(logits,tokens,ordinary,enabled)
        if self.replay_hot is None:
            raise ValueError("Missing stored exploration channel during replay")
        digits=torch.tensor(self.digit_ids,device=logits.device)
        padded=torch.nn.functional.pad(tokens,(8,0),value=-1)
        windows=padded.unfold(1,8,1)[:,:tokens.shape[1]]
        equal_count=(tokens.eq(self.tokens["="]) | tokens.eq(self.tokens[" ="])).cumsum(1)
        previous=torch.nn.functional.pad(equal_count[:,:-1],(1,0))
        on=self.window_mask(windows,digits) & (previous>=3) & (previous<=4)
        on &= torch.as_tensor(enabled,device=logits.device)[:,None] & self.replay_hot[:,None]
        values=logits.index_select(-1,digits).float()
        new=self.conditional_logits(values)
        is_digit=tokens[:,:,None].eq(digits)
        delta=((new-values)*is_digit).sum(-1)
        return base + (delta * on).to(base.dtype)

    replay_hot=None
