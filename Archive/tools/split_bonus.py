"""Bounded within-group credit for an exact final with a connected written split."""
import json
from linked_surface import working_equations, written_chain
from fresh_hierarchy import syntax
from reward import parse_answer

BONUSES = {"bonus10": 0.10, "bonus30": 0.30}


def group_credit(expression, texts, label, bonus):
    if len(texts) != 8 or bonus not in BONUSES.values():
        raise ValueError("Expected eight completions and a registered bonus")
    correct = [parse_answer(text) == label for text in texts]
    eligible = [exact and written_chain(expression, text) for exact, text in zip(correct, texts)]
    fraction = sum(eligible) / len(eligible)
    weight = 1.0 if 0 < sum(correct) < len(texts) else 0.25
    offsets = [weight * bonus * (bit - fraction) for bit in eligible]
    return dict(correct=sum(correct), eligible=eligible, offsets=offsets)


def product_pair(expression, text):
    """Identify two written products sharing an original factor on either side of an equality."""
    original = syntax(expression)
    if not isinstance(original, tuple) or original[0] != 'Sub' or original[1][0] != 'Mult':
        return False, False
    a, b = original[1][1:]
    partners = {a: set(), b: set()}
    def visit(node):
        if not isinstance(node, tuple):
            return
        op, left, right = node
        if op == 'Mult' and isinstance(left, str) and isinstance(right, str):
            for common, part in ((left,right), (right,left)):
                if common in partners and part != (b if common == a else a):
                    partners[common].add(part)
        visit(left)
        visit(right)
    for sides in working_equations(text.splitlines()):
        for side in sides:
            visit(side)
    pairs = {f: p for f,p in partners.items() if len(p) >= 2}
    return bool(pairs), any((b if f == a else a)[-1] in p for f,p in pairs.items())


def compare_groups(records, labels):
    groups = {}
    for row in records:
        group = groups.setdefault(row['expression'], {})
        if row['draw'] in group:
            raise ValueError('Duplicate draw')
        group[row['draw']] = row['completion']
    contrasts = []
    for q, group in groups.items():
        texts = [group[i] for i in range(8)]
        small, large = [group_credit(q, texts, labels[q], bonus) for bonus in BONUSES.values()]
        contrasts.extend(b - a for a, b in zip(small['offsets'], large['offsets']))
    return dict(groups=len(groups), differing_groups=sum(any(contrasts[i:i+8]) for i in range(0,len(contrasts),8)),
                adjusted_draws=sum(v != 0 for v in contrasts), max_absolute_difference=max(map(abs,contrasts)),
                mean_absolute_difference=sum(map(abs,contrasts))/len(contrasts))


def trainer(arm, labels, log):
    def wrap(parent):
        class SplitTrainer(parent):
            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                if self.accelerator.num_processes != 1 or len(inputs) != 32:
                    raise ValueError("Expected four G8 groups on one L4")
                texts = self.processing_class.batch_decode(batch['completion_ids'], skip_special_tokens=True)
                before = batch['advantages']
                after = before.clone()
                with log.open('a') as stream:
                    for i in range(0, len(inputs), 8):
                        q = inputs[i]['expression']
                        if any(x['expression'] != q for x in inputs[i:i+8]):
                            raise ValueError('Mixed questions')
                        data = group_credit(q, texts[i:i+8], labels[q], BONUSES[arm])
                        after[i:i+8] += before.new_tensor(data['offsets'])
                        stream.write(json.dumps(dict(expression=q,update=self.state.global_step+1,**data,
                                                     before=before[i:i+8].tolist(),after=after[i:i+8].tolist()))+'\n')
                batch['advantages'] = after
                return batch
        return SplitTrainer
    return wrap
