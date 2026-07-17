"""
q_learning.py

Decentralized multi-agent tabular Q-learning for the KDN knowledge plane.

Each CF-AP is its own agent with its own small Q-table indexed by its
local discretized demand state (0..max_bucket) -> one Q-value per action
(idle / cellular / cell-free). All agents are trained on the SAME shared
reward each step ("team reward" decentralized Q-learning) -- a standard,
simple way to do multi-agent RL without a joint action space blowing up
combinatorially (3^num_cf_aps would be intractable to search jointly;
per-agent tables of size num_states x 3 are trivial).

Because the environment's state transitions are exogenous (the next
control interval's traffic realization doesn't depend on this interval's
mode choices), this is really a *contextual bandit* dressed as Q-learning
-- which is why gamma defaults to 0. Set gamma > 0 if you extend the
environment so an agent's action has a lasting effect on future state
(e.g. thermal/queueing carry-over).
"""
import numpy as np


class MultiAgentQLearning:
    def __init__(self, num_agents, num_states, num_actions=3,
                 alpha=0.2, gamma=0.0, seed=0):
        self.num_agents = num_agents
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.rng = np.random.RandomState(seed)
        self.q = [np.zeros((num_states, num_actions)) for _ in range(num_agents)]

    def select_actions(self, states, epsilon):
        actions = []
        for i, s in enumerate(states):
            if self.rng.rand() < epsilon:
                actions.append(self.rng.randint(self.num_actions))
            else:
                actions.append(int(np.argmax(self.q[i][s])))
        return actions

    def update(self, states, actions, reward, next_states):
        for i in range(self.num_agents):
            s, a, s2 = states[i], actions[i], next_states[i]
            best_next = np.max(self.q[i][s2])
            td_target = reward + self.gamma * best_next
            td_error = td_target - self.q[i][s, a]
            self.q[i][s, a] += self.alpha * td_error

    def greedy_actions(self, states):
        return [int(np.argmax(self.q[i][s])) for i, s in enumerate(states)]

    def save(self, path):
        np.savez(path, **{f"agent_{i}": q for i, q in enumerate(self.q)})

    @classmethod
    def load(cls, path, num_agents, num_states, num_actions=3):
        data = np.load(path)
        obj = cls(num_agents, num_states, num_actions)
        for i in range(num_agents):
            obj.q[i] = data[f"agent_{i}"]
        return obj
