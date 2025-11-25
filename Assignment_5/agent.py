import numpy as np
import json

class SARSAAgent:
    def __init__(self, state_space_size, action_space_size, learning_rate=0.1, discount_factor=0.99, exploration_rate=1.0, exploration_decay=0.999, min_exploration_rate=0.01):
        self.state_space_size = state_space_size
        self.action_space_size = action_space_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_decay = exploration_decay
        self.epsilon_min = min_exploration_rate

        self.q_table = np.zeros((state_space_size, action_space_size))

        # Define discrete actions
        self.discrete_actions = self._define_discrete_actions()
        if action_space_size != len(self.discrete_actions):
            raise ValueError(f"action_space_size ({action_space_size}) does not match the number of defined discrete actions ({len(self.discrete_actions)}).")

    def _define_discrete_actions(self):
        """Defines a set of discrete actions mapped to the continuous action space."""
        actions = []
        # Action 0: Close all fingers
        actions.append(np.full(16, -0.01))
        # Action 1: Open all fingers
        actions.append(np.full(16, 0.01))
        # Add more actions to encourage rotation
        # Action 2: Close thumb, index, middle; open others
        action2 = np.full(16, 0.01)
        action2[[1, 0, 2, 3, 5, 4]] = -0.02 # Thumb, index, middle finger joints
        actions.append(action2)
        # Action 3: Open thumb, index, middle; close others
        action3 = np.full(16, -0.01)
        action3[[1, 0, 2, 3, 5, 4]] = 0.02
        actions.append(action3)

        return actions

    def get_state(self, obs):
        """Discretizes the continuous observation to a single integer state."""
        # obs contains finger qpos (16) and object pose (7)
        object_pose = obs[-7:]
        orientation_quat = object_pose[3:] # x, y, z, w

        # Convert quaternion to Euler angles (yaw is what we care about for z-rotation)
        # w, x, y, z
        q = np.array([orientation_quat[3], orientation_quat[0], orientation_quat[1], orientation_quat[2]])
        
        # yaw
        yaw = np.arctan2(2.0 * (q[1] * q[2] + q[0] * q[3]), q[0] * q[0] + q[1] * q[1] - q[2] * q[2] - q[3] * q[3])
        
        # Discretize yaw into bins
        # Yaw is in [-pi, pi]. We'll map it to [0, 2*pi] and then to bins
        yaw_positive = (yaw + np.pi) % (2 * np.pi)
        
        # 12 bins of 30 degrees each
        num_bins = self.state_space_size
        state = int(yaw_positive / (2 * np.pi) * num_bins)
        
        return min(state, num_bins - 1) # Ensure it's within bounds

    def get_action(self, state, deterministic=False):
        """
        Chooses an action using an epsilon-greedy policy.
        If deterministic is True, it will always choose the best action.
        """
        if deterministic or np.random.rand() > self.epsilon:
            # Exploit: choose the best action from Q-table
            return np.argmax(self.q_table[state, :])
        else:
            # Explore: choose a random action
            return np.random.randint(0, self.action_space_size)

    def learn(self, state, action, reward, next_state, next_action):
        """
        Updates the Q-table using the SARSA update rule.
        """
        predict = self.q_table[state, action]
        target = reward + self.gamma * self.q_table[next_state, next_action]
        self.q_table[state, action] += self.lr * (target - predict)

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path):
        """Saves the Q-table to a file."""
        with open(path, 'w') as f:
            json.dump(self.q_table.tolist(), f)

    def load(self, path):
        """Loads the Q-table from a file."""
        with open(path, 'r') as f:
            self.q_table = np.array(json.load(f))

    def get_action_vector(self, action_index):
        """Returns the continuous action vector for a given discrete action index."""
        return self.discrete_actions[action_index]