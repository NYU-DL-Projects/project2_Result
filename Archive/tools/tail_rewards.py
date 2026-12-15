"""Shape complete terminal-answer errors only when all eight target answers miss."""

ARMS = ("cap100", "cap500", "smooth")


def final_rewards(predictions, label, invalid, *, is_target, mode):
    if mode not in ARMS or len(predictions) != 8:
        raise ValueError("Expected a registered reward and eight final predictions")
    if not is_target or label in predictions:
        return [float(p == label) for p in predictions]

    def reward(value):
        if value == invalid:
            return -1.0
        distance = abs(value - label)
        if mode == "smooth":
            return -distance / (100 + distance)
        cap = 100 if mode == "cap100" else 500
        return -min(distance, cap) / cap

    return [reward(value) for value in predictions]
