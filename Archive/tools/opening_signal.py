"""Measure reward and gradient contrasts where an opener can take either route."""
import re
from statistics import mean

from group_recipes import TEMPLATES, template_of
from linked_credit import linked_credit
from place_value import linked_styles
from reward import parse_answer


def split_premium(expression, completion, gold, correct_work_reward=1.1):
    score = linked_credit(expression, completion, gold, correct_work_reward)
    if (template_of(expression) == TEMPLATES[-1] and expression.split()[2][-1] != "0"
            and parse_answer(completion) == gold
            and linked_styles(expression, completion, exact_place=True, split_factor="second")):
        return 2.0
    return score


def opening_choice(expression, text):
    """Mirror the binary token decision when the model starts with the source digits."""
    first, second, _ = expression.split()[::2]
    pattern = re.compile(r"^" + first + r" *\* *" + second[0] + r"(.)", re.DOTALL)
    match = pattern.match(text)
    return None if match is None else match[1] == "0"


def positive_contrast(expression, texts, gold, adv):
    choices = [opening_choice(expression, t) for t in texts]
    opening = [a for c,a in zip(choices, adv) if c is True]
    competing = [a for c,a in zip(choices, adv) if c is False]
    correct_link = any(c is True and parse_answer(t) == gold and
                       linked_styles(expression, t, exact_place=True, split_factor="second")
                       for c,t in zip(choices, texts))
    return bool(opening and competing and correct_link and mean(opening) - mean(competing) >= 0.1)
