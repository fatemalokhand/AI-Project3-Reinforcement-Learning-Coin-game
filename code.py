# import statements
import os
import csv
from collections import defaultdict

class td_qlearning:
  eps = 0.00000001
  max_iterations = 1000
  alpha = 0.10
  gamma = 0.90

  def __init__(self, directory):
    self.Q = {}  # Q-table
    self.rewards = {}
    self.trials = []

    for file in os.listdir(directory):
      if file.endswith(".csv"):
        filepath = os.path.join(directory, file)
        trial_seq = []
        with open(filepath, newline='') as csvfile:
          reader = csv.reader(csvfile)
          for row in reader:
            if len(row) < 2:
              continue
            s, a = row[0], row[1]
            state = str(s).strip()
            action = None if a.strip() == '-' else int(a)
            trial_seq.append((state, action))

            # Initialize Q-values with rewards for non-terminal states
            if action is not None:
              self.Q[(state, action)] = self.reward(state)
        self.trials.append(trial_seq)

    for i in range(self.max_iterations):
      change = 0
      for trial_seq in self.trials:
        for k in range(len(trial_seq)):
          curr_state, curr_action = trial_seq[k]
          
          if curr_action is None:
            continue
          
          curr_reward = self.reward(curr_state)  # Use current state's reward
          old_q = self.Q.get((curr_state, curr_action), 0.0)
          
          if k + 1 < len(trial_seq):
            next_state, next_action = trial_seq[k + 1]
            
            if next_action is None:
              next_q = self.reward(next_state)
            else:
              actions = self.available_actions(next_state)
              max_q = float('-inf')
              for action in actions:
                q_value = self.Q.get((next_state, action), 0.0)
                max_q = max(max_q, q_value)
              next_q = max_q if max_q != float('-inf') else 0.0
          else:
            next_q = 0.0

          new_q = old_q + self.alpha * (curr_reward + self.gamma * next_q - old_q)
          
          self.Q[(curr_state, curr_action)] = new_q
          change = max(change, abs(new_q - old_q))

      if change < self.eps:
        break

  def qvalue(self, state, action):
    return self.Q.get((state, action), self.reward(state))

  def policy(self, state):
    actions = self.available_actions(state)
    if not actions:
      return 0
    q_vals = [(a, self.Q.get((state, a), 0)) for a in actions] # get Q-values for all available actions
    best_q = max(q_vals, key=lambda x: x[1])[1] # find the highest Q-value
    best_actions = [a for a, q in q_vals if q == best_q]
    return max(best_actions)

  def reward(self, state):
    try:
      c_bag, c_agent, c_opponent, winner = state.split('/')
      c_bag, c_agent, c_opponent = int(c_bag), int(c_agent), int(c_opponent)
    except:
      return 0
    if winner == 'A':
      reward = c_agent
    elif winner == 'O':
      reward = -c_agent
    else:
      reward = 0
    self.rewards[state] = reward
    return reward

  def available_actions(self, state):
    try:
      c_bag = int(state.split('/')[0])
    except:
      return []
    if c_bag == 1:
      return [1]
    elif c_bag == 2:
      return [1, 2]
    elif c_bag >= 3:
      return [1, 2, 3]
    return []
