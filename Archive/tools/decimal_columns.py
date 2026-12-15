"""Identify tens and hundreds from decimal glyph positions in a sampled equation result."""
from written_digit_forks import result_digits


def middle_places(text, allowed):
    digits = result_digits(text)
    selected = []
    for slot in allowed:
        prefix,character = digits[slot]
        start = len(prefix)
        if text[start:start+1] != character:
            raise ValueError("Selected prefix differs from the sampled text")
        # Count the decimal glyphs remaining in this token span, without reading a label.
        i = start+1
        while i < len(text) and text[i] in "0123456789":
            i += 1
        if i-start-1 in (1,2):
            selected.append(slot)
    return selected
