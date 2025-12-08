import numpy as np

class SARSAAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Initialize Q-table with zeros
        self.q_table = np.zeros((self.n_states, self.n_actions))

    def discretize_state(self, z_rotation):
        """
        Discretizes the continuous z-rotation (-180 to 180) into a state index.
        We'll use 36 bins, each representing 10 degrees.
        """
        # Normalize rotation to be in [0, 360)
        normalized_rotation = z_rotation + 180
        # Calculate bin index
        bin_index = int(normalized_rotation / 10)
        # Ensure the index is within bounds [0, 35]
        return np.clip(bin_index, 0, self.n_states - 1)

    def choose_action(self, state):
        """
        Chooses an action using an epsilon-greedy policy.
        """
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)  # Explore
        else:
            return np.argmax(self.q_table[state, :])  # Exploit

    def update(self, state, action, reward, next_state, next_action):
        """
        Updates the Q-table using the SARSA update rule.
        Q(s, a) <- Q(s, a) + alpha * (r + gamma * Q(s', a') - Q(s, a))
        """
        current_q = self.q_table[state, action]
        next_q = self.q_table[next_state, next_action]
        target = reward + self.gamma * next_q
        
        self.q_table[state, action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def save_q_table(self, filepath="q_table.npy"):
        np.save(filepath, self.q_table)

    def load_q_table(self, filepath="q_table.npy"):
        self.q_table = np.load(filepath)