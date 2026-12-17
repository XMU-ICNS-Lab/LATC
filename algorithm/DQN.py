import math
import random

import numpy as np
import torch
from torch import nn


class DQN:

    def __init__(
        self, n_states, n_actions, Q_gamma, epsilon, epsi_low, alpha,
        learning_begin, decay, capacity, batch_size,
    ):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.n_actions = n_actions
        self.gamma = Q_gamma
        self.epsilon = epsilon
        self.epsilon_min = epsi_low
        self.learning_rate = alpha
        self.learning_begin = learning_begin
        self.decay = max(float(decay), 1.0)
        self.capacity = capacity
        self.batch_size = batch_size
        self.online_network = self._build_network(n_states, n_actions)
        self.target_network = self._build_network(n_states, n_actions)
        self.reset()

    def _build_network(self, n_states, n_actions):
        return nn.Sequential(
            nn.Linear(n_states, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        ).to(self.device)

    def choose_action(self, state):
        step = self.steps
        self.steps += 1
        if step <= self.learning_begin:
            return random.randrange(self.n_actions)

        epsilon = self.epsilon_min + (self.epsilon - self.epsilon_min) * math.exp(
            -2.0 * (step - self.learning_begin) / self.decay
        )
        if random.random() < epsilon:
            return random.randrange(self.n_actions)

        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return int(self.online_network(state_tensor).argmax().item())

    def learn(self, state, next_state, action, reward):
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append((state, action, reward, next_state))
        if len(self.buffer) <= self.batch_size:
            return

        states, actions, rewards, next_states = zip(*random.sample(self.buffer, self.batch_size))
        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            target = rewards + self.gamma * self.target_network(next_states).amax(dim=1)
        predicted = self.online_network(states).gather(1, actions).squeeze(1)
        loss = nn.functional.mse_loss(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.learn_step_counter += 1
        if self.learn_step_counter % 50 == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

    def reset(self):
        for layer in self.online_network:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.optimizer = torch.optim.Adam(self.online_network.parameters(), lr=self.learning_rate)
        self.buffer = []
        self.steps = 0
        self.learn_step_counter = 0
