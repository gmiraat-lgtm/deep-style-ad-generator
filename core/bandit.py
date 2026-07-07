"""RL Bandit Module for Ad Style Selection"""
import numpy as np
import random
from collections import defaultdict

STYLE_OPTIONS = ['minimal', 'luxury', 'vibrant', 'experimental']
THEME_OPTIONS = ['neutral', 'bright', 'dark', 'warm', 'minimal']
POSITION_OPTIONS = ['center', 'bottom', 'left', 'right']

PROFILE_ACTION_MATCH = {
    'minimal': {'preferred_styles': ['minimal'], 'preferred_themes': ['minimal', 'neutral'], 'preferred_positions': ['center']},
    'luxury': {'preferred_styles': ['luxury'], 'preferred_themes': ['dark', 'warm'], 'preferred_positions': ['center', 'bottom']},
    'vibrant': {'preferred_styles': ['vibrant', 'experimental'], 'preferred_themes': ['bright', 'warm'], 'preferred_positions': ['center', 'left', 'right']}
}

def generate_action_space():
    actions = []
    action_id = 0
    for style in STYLE_OPTIONS:
        for theme in THEME_OPTIONS:
            for position in POSITION_OPTIONS:
                action = {'id': action_id, 'style': style, 'theme': theme, 'position': position}
                actions.append(action)
                action_id += 1
    return actions

def calculate_reward(cv_score, nlp_score, profile_match=1.0, weights={'cv': 0.4, 'nlp': 0.4, 'profile': 0.2}):
    reward = weights['cv'] * cv_score + weights['nlp'] * nlp_score + weights['profile'] * profile_match
    noise = np.random.normal(0, 0.02)
    reward = np.clip(reward + noise, 0, 1)
    return reward

def calculate_profile_action_match(action, profile):
    if profile not in PROFILE_ACTION_MATCH:
        return 0.5
    prefs = PROFILE_ACTION_MATCH[profile]
    score = 0.0
    if action['style'] in prefs['preferred_styles']:
        score += 0.4
    else:
        score += 0.1
    if action['theme'] in prefs['preferred_themes']:
        score += 0.4
    else:
        score += 0.1
    if action['position'] in prefs['preferred_positions']:
        score += 0.2
    else:
        score += 0.05
    return score

class EpsilonGreedyBandit:
    def __init__(self, actions, epsilon=0.1, decay=0.995):
        self.actions = actions
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.decay = decay
        self.estimates = defaultdict(lambda: {'sum': 0.0, 'count': 0})
        self.history = []
    def select_action(self, profile):
        if random.random() < self.epsilon:
            action = random.choice(self.actions)
            explore = True
        else:
            action = self._get_best_action(profile)
            explore = False
        return action, explore
    def _get_best_action(self, profile):
        best_action = None
        best_value = -float('inf')
        for action in self.actions:
            key = (profile, action['id'])
            est = self.estimates[key]
            if est['count'] == 0:
                value = float('inf')
            else:
                value = est['sum'] / est['count']
            if value > best_value:
                best_value = value
                best_action = action
        return best_action if best_action else random.choice(self.actions)
    def update(self, profile, action, reward):
        key = (profile, action['id'])
        self.estimates[key]['sum'] += reward
        self.estimates[key]['count'] += 1
        self.epsilon = max(0.01, self.epsilon * self.decay)
        self.history.append({'profile': profile, 'action_id': action['id'], 'reward': reward, 'epsilon': self.epsilon})
    def get_average_reward(self, window=50):
        if len(self.history) < window:
            rewards = [h['reward'] for h in self.history]
        else:
            rewards = [h['reward'] for h in self.history[-window:]]
        return np.mean(rewards) if rewards else 0.0
    def reset(self):
        self.epsilon = self.initial_epsilon
        self.estimates = defaultdict(lambda: {'sum': 0.0, 'count': 0})
        self.history = []

class UCBBandit:
    def __init__(self, actions, c=2.0):
        self.actions = actions
        self.c = c
        self.estimates = defaultdict(lambda: {'sum': 0.0, 'count': 0})
        self.total_steps = defaultdict(int)
        self.history = []
    def select_action(self, profile):
        self.total_steps[profile] += 1
        t = self.total_steps[profile]
        best_action = None
        best_ucb = -float('inf')
        for action in self.actions:
            key = (profile, action['id'])
            est = self.estimates[key]
            if est['count'] == 0:
                ucb = float('inf')
            else:
                mean_reward = est['sum'] / est['count']
                exploration_bonus = self.c * np.sqrt(np.log(t) / est['count'])
                ucb = mean_reward + exploration_bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_action = action
        return best_action, False
    def update(self, profile, action, reward):
        key = (profile, action['id'])
        self.estimates[key]['sum'] += reward
        self.estimates[key]['count'] += 1
        self.history.append({'profile': profile, 'action_id': action['id'], 'reward': reward})
    def get_average_reward(self, window=50):
        if len(self.history) < window:
            rewards = [h['reward'] for h in self.history]
        else:
            rewards = [h['reward'] for h in self.history[-window:]]
        return np.mean(rewards) if rewards else 0.0
    def reset(self):
        self.estimates = defaultdict(lambda: {'sum': 0.0, 'count': 0})
        self.total_steps = defaultdict(int)
        self.history = []

class AdBandit:
    def __init__(self, actions, algorithm='epsilon_greedy', **kwargs):
        self.actions = actions
        self.algorithm = algorithm
        if algorithm == 'epsilon_greedy':
            epsilon = kwargs.get('epsilon', 0.1)
            decay = kwargs.get('decay', 0.995)
            self.bandit = EpsilonGreedyBandit(actions, epsilon=epsilon, decay=decay)
        elif algorithm == 'ucb':
            c = kwargs.get('c', 2.0)
            self.bandit = UCBBandit(actions, c=c)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    def select_action(self, profile):
        return self.bandit.select_action(profile)
    def update(self, profile, action, reward):
        self.bandit.update(profile, action, reward)
    def get_best_action(self, profile):
        if hasattr(self.bandit, '_get_best_action'):
            return self.bandit._get_best_action(profile)
        else:
            action, _ = self.bandit.select_action(profile)
            return action
    def get_history(self):
        return self.bandit.history
    def reset(self):
        self.bandit.reset()
