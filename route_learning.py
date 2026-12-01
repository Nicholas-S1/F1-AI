
import random

# ==========================================
# ROUTE LEARNING (which way to go at a fork)
# ==========================================
#
# On a track with a shortcut, each car decides at the fork
# whether to take the "shortcut" or stay on the "normal"
# road. That choice is learned separately from driving:
# every route keeps a running value of how well attempts
# on it went, and the car usually picks the better one.
#
# stats = {route: {"attempts": int, "laps": int, "value": float}}

ROUTES = ("normal", "shortcut")

# Try each route at least this many times before
# trusting the values
MIN_TRIES = 5

# Chance of trying the other route anyway while training
ROUTE_EXPLORATION = 0.10

# SHORTCUT PRACTICE
# The shortcut is harder, so early on it scores worse and
# would almost never be picked, which means it never gets
# practised and never improves. While training, the car
# therefore takes the shortcut on this share of attempts
# until it has finished SHORTCUT_PRACTICE_LAPS laps
# through it; after that the route scores decide.
#
# Practice also stops after SHORTCUT_PRACTICE_MAX_TRIES
# shortcut attempts. Some cars never manage the shortcut
# (each car learns differently); giving up lets them go
# back to the normal route and still finish the race.
SHORTCUT_PRACTICE_SHARE = 0.4
SHORTCUT_PRACTICE_LAPS = 20
SHORTCUT_PRACTICE_MAX_TRIES = 300

# Value of an attempt: a finished lap is worth 1 plus a
# bonus for speed, so a faster route scores higher.
# An unfinished attempt is worth the fraction of the lap
# it reached (0-1), so before any laps are finished the
# route that gets further still scores higher.
FINISH_VALUE = 1.0
SPEED_BONUS = 10.0


def _entry(stats, route):
    return stats.setdefault(
        route, {"attempts": 0, "laps": 0, "value": 0.0}
    )


def choose_route(stats, explore):
    """Pick "normal" or "shortcut".

    explore=True while training (try both routes),
    False in evaluation (always the best known route)."""
    entries = {route: _entry(stats, route) for route in ROUTES}

    if explore:
        untried = [
            route for route in ROUTES
            if entries[route]["attempts"] < MIN_TRIES
        ]

        if untried:
            return random.choice(untried)

        shortcut = entries["shortcut"]
        still_practising = (
            shortcut["laps"] < SHORTCUT_PRACTICE_LAPS
            and shortcut["attempts"] < SHORTCUT_PRACTICE_MAX_TRIES
        )
        if still_practising and random.random() < SHORTCUT_PRACTICE_SHARE:
            return "shortcut"

        if random.random() < ROUTE_EXPLORATION:
            return random.choice(ROUTES)

    # Best value wins; a tie is broken at random
    best_value = max(entry["value"] for entry in entries.values())
    best = [
        route for route in ROUTES
        if entries[route]["value"] == best_value
    ]
    return random.choice(best)


def update_route(stats, route, learning_rate, finished,
                 used_shortcut, attempt_time, progress=0.0):
    """Learn from one attempt that chose `route`.
    `progress` is the percent of the lap reached."""
    entry = _entry(stats, route)
    entry["attempts"] += 1

    # Choosing the shortcut but not getting through it
    # counts as a failure for the shortcut
    succeeded = finished and (used_shortcut or route == "normal")

    if succeeded:
        entry["laps"] += 1
        outcome = FINISH_VALUE + SPEED_BONUS / max(attempt_time, 1.0)
    else:
        # Partial credit, kept below any finished lap
        outcome = min(progress, 99.0) / 100.0 * FINISH_VALUE

    # Move the value a step toward this outcome
    # (same idea as the Q-learning update)
    entry["value"] += learning_rate * (outcome - entry["value"])
