
# ==========================================
# BEST ATTEMPT RECORDING
# ==========================================
#
# Each car remembers the action sequence of its best
# training attempt on every track. The physics uses a
# fixed time step and no randomness, so playing the same
# actions back from the start line reproduces the run
# exactly (as long as the car's top speed is the same).
#
# An attempt is a dict:
#   finished  - True if the lap was completed
#   progress  - percent of the lap reached
#   time      - seconds the attempt lasted
#   actions   - one action per decision, in order
#   max_speed - the car's top speed during the run
#   shortcut  - True if the shortcut was used
#   route     - route chosen at the fork (or None)


def attempt_score(attempt):
    """Sort key: higher is better.

    A finished lap beats any unfinished attempt; between
    finished laps the faster time wins; between unfinished
    attempts the one that got further wins (then the
    quicker one)."""
    if attempt["finished"]:
        return (1, -attempt["time"])

    return (0, attempt["progress"], -attempt["time"])


def is_better(candidate, current):
    """True if `candidate` beats `current` (or there is
    no current best yet)."""
    if current is None:
        return True

    return attempt_score(candidate) > attempt_score(current)


def keep_best(current, candidate):
    """Return whichever of the two attempts is better."""
    if is_better(candidate, current):
        return candidate

    return current


def replay_action(best, decision_index):
    """The recorded action for this decision, or None once
    the recording has run out (or there is none)."""
    if best is None:
        return None

    actions = best["actions"]

    if decision_index < len(actions):
        return actions[decision_index]

    return None
