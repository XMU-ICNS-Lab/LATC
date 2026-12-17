# -*- coding: utf-8 -*-
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQN_LATC:

    def __init__(self, n_states, n_actions, Q_gamma=0.8,
                 epsilon=0.99, epsi_low=1, alpha=0.008,
                 learning_begin=50, decay=200, capacity=60000,
                 batch_size=32):
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.state_space_dim = n_states
        self.action_space_dim = n_actions
        self.Q_gamma = Q_gamma
        self.epsi_high = epsilon
        self.epsi_low = epsi_low
        self.decay = max(float(decay), 1.0)
        self.lr = alpha
        self.capacity = int(capacity)
        self.batch_size = int(batch_size)
        self.learning_begin = int(learning_begin)
        self.steps = 0
        self.learn_step_counter = 0
        self.buffer = []

        self.Q_eval_net = Net(
            self.state_space_dim, 256, self.action_space_dim
        ).to(self.device)

        self.Q_target_net = Net(
            self.state_space_dim, 256, self.action_space_dim
        ).to(self.device)
        self.Q_target_net.load_state_dict(self.Q_eval_net.state_dict())
        self.Q_optimizer = optim.Adam(self.Q_eval_net.parameters(), lr=self.lr)

    def choose_action(self, state_results):
        epsilon_value = self.epsi_low + (
            self.epsi_high - self.epsi_low
        ) * math.exp(-2.0 * (self.steps - self.learning_begin) / self.decay)
        epsilon_value = max(self.epsi_low, min(self.epsi_high, epsilon_value))
        if self.steps <= self.learning_begin or random.random() < epsilon_value:
            action_idx = random.randrange(self.action_space_dim)
        else:
            state = torch.as_tensor(
                state_results, dtype=torch.float32, device=self.device
            ).view(1, -1)
            with torch.no_grad():
                action_idx = int(self.Q_eval_net(state).argmax(dim=1).item())
        self.steps += 1
        return action_idx

    def put(self, *transition):
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(transition)

    def learn(self, state, next_state, action, reward):
        self.put(state, action, reward, next_state)
        if len(self.buffer) <= self.batch_size:
            return {}
        samples = random.sample(self.buffer, self.batch_size)
        states, actions, rewards, next_states = zip(*samples)
        states = torch.as_tensor(
            np.asarray(states),
            dtype=torch.float32,
            device=self.device,
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device,
        ).view(-1, 1)

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1)

        next_states = torch.as_tensor(
            np.asarray(next_states),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            target = rewards + self.Q_gamma * self.Q_target_net(
                next_states
            ).max(dim=1, keepdim=True).values
        prediction = self.Q_eval_net(states).gather(1, actions)
        loss = nn.functional.mse_loss(prediction, target)
        self.Q_optimizer.zero_grad()
        loss.backward()
        self.Q_optimizer.step()
        self.learn_step_counter += 1
        if self.learn_step_counter % 50 == 0:
            self.Q_target_net.load_state_dict(self.Q_eval_net.state_dict())
        return {}

    def reset(self):
        self.Q_eval_net.apply(_reset_layer)
        self.Q_target_net.load_state_dict(self.Q_eval_net.state_dict())
        self.Q_optimizer = optim.Adam(self.Q_eval_net.parameters(), lr=self.lr)
        self.buffer = []
        self.learn_step_counter = 0
        self.steps = 0


class Net(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, output_size)

    def forward(self, state):
        state = torch.relu(self.linear1(state))
        state = torch.relu(self.linear2(state))
        return self.linear3(state)


def _reset_layer(layer):
    if hasattr(layer, "reset_parameters"):
        layer.reset_parameters()
