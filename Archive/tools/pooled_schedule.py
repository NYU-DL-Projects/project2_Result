"""Arrange four G8 subgroups at a time without adding prompt IDs or demonstrations."""
from random import Random

def training_batches(rows, focus, seed, passes=2):
    questions = [row["expression"] for row in rows]
    if len(set(questions)) != len(rows) or not focus or not set(focus)<=set(questions):
        raise ValueError("Each registered training expression must exist exactly once")
    other = [q for q in questions if q not in focus]
    if len(other)%4 or passes<1:
        raise ValueError("Anchor prompts must fill sets of four")
    rng = Random(seed)
    rng.shuffle(other)
    batches = [other[i:i+4] for i in range(0,len(other),4)]
    batches.extend([[q]*4 for _ in range(passes) for q in sorted(focus)])
    rng.shuffle(batches)
    return batches

class ScheduledSampler:
    def __init__(self, expressions, batches, repeat):
        indexes = {q:i for i,q in enumerate(expressions)}
        if len(indexes)!=len(expressions) or repeat!=2:
            raise ValueError("Expected the registered L4 gradient accumulation")
        if not batches or any(len(qs)!=4 for qs in batches):
            raise ValueError("Each update must have exactly 32 draws")
        self.groups = [[indexes[q] for q in qs] for qs in batches]
        self.repeat = repeat
    def __iter__(self):
        for batch in self.groups:
            for _ in range(self.repeat):
                for i in batch:
                    yield from [i]*8
    def __len__(self):
        return len(self.groups)*32*self.repeat
