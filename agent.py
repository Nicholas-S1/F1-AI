
import random


class QLearningAgent:
    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0
    ):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon

        self.q_table = {}

        self.actions = [
            "accelerate_straight",
            "accelerate_left",
            "accelerate_right",
            "brake_straight",
            "brake_left",
            "brake_right",
            "coast_straight"
        ]

    def choose_action(self, state, greedy=False):
        if greedy and state not in self.q_table:
            return self.actions[0]

        if state not in self.q_table:
            self.q_table[state] = {
                action: 0.0 for action in self.actions
            }

        if not greedy and random.random() < self.epsilon:
            return random.choice(self.actions)

        values = self.q_table[state]
        best_value = max(values.values())

        best_actions = [
            action
            for action, value in values.items()
            if value == best_value
        ]

        return best_actions[0] if greedy else random.choice(best_actions)

    def learn(
        self,
        state,
        action,
        reward,
        next_state,
        done=False
    ):
        for s in (state, next_state):
            if s not in self.q_table:
                self.q_table[s] = {
                    a: 0.0 for a in self.actions
                }

        old_q = self.q_table[state][action]

        if done:
            max_next_q = 0.0
        else:
            max_next_q = max(
                self.q_table[next_state].values()
            )

        new_q = (
            (1 - self.learning_rate) * old_q
            + self.learning_rate * (
                reward
                + self.discount_factor * max_next_q
            )
        )

        self.q_table[state][action] = new_q

        return new_q


def get_state(sensor_distances):
    state = []

    for distance in sensor_distances:
        if distance <= 30:
            category = "near"
        elif distance <= 80:
            category = "medium"
        elif distance <= 150:
            category = "far"
        else:
            # Only the long-range sensors (up to 300)
            # can see this far
            category = "very_far"

        state.append(category)

    return tuple(state)
