# -*- coding: utf-8 -*-

import numpy as np

from algorithm.DQN import DQN
from parameter_setting import parameter_setting as ps


class Jammer_LATC:

    def __init__(self, action_map, params):
        self.action_map = action_map
        self.agent = DQN(**params)

    @staticmethod
    def build_state(channel_gain, tx_channel=None, tx_power=0.0):
        state = np.zeros(ps.JAMMER_STATE_DIM, dtype=np.float32)
        state[0] = channel_gain / ps.MAX_CHANNEL_GAIN
        state[1:] = np.where(
            ps.CHANNEL_SET == tx_channel, tx_power / ps.POWER_SET.max(), 0.0
        )
        return state

    def choose_action(self, state):
        action_idx = self.agent.choose_action(state)
        return action_idx, self.action_map[action_idx]

    def learn(self, state, next_state, action_idx, sinr, jammer_power):
        jammer_reward = -sinr - ps.JAMMER_POWER_WEIGHT * jammer_power
        self.agent.learn(state, next_state, action_idx, jammer_reward)

    def reset(self):
        self.agent.reset()
