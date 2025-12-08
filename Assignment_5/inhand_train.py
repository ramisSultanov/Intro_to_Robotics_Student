import os
import numpy as np
import time
import signal
import pandas as pd
from inhand_env import CanRotateEnv
from agent import SARSAAgent

# --- Configuration ---
LOG_DIR = "sarsa_logs/"
os.makedirs(LOG_DIR, exist_ok=True)
MODEL_PATH = os.path.join(LOG_DIR, "q_table.npy")
REPORT_PATH = os.path.join(LOG_DIR, "report.csv")

TOTAL_EPISODES = 10000
MAX_STEPS_PER_EPISODE = 300  # From inhand_env.py

# SARSA Hyperparameters
ALPHA = 0.1          # Learning rate
GAMMA = 0.99         # Discount factor
EPSILON = 1.0        # Initial exploration rate
EPSILON_DECAY = 0.9995 # Epsilon decay rate per episode
MIN_EPSILON = 0.05   # Minimum exploration rate

N_STATES = 36 # 36 bins of 10 degrees for Z rotation
N_ACTIONS = 4 # As defined in the modified env

# --- Initialize Environment and Agent ---
env = CanRotateEnv(render_mode="headless")  # Use "human" to watch training
agent = SARSAAgent(
    n_states=N_STATES,
    n_actions=N_ACTIONS,
    alpha=ALPHA,
    gamma=GAMMA,
    epsilon=EPSILON,
    epsilon_decay=EPSILON_DECAY,
    min_epsilon=MIN_EPSILON
)

# --- Graceful Exit Handler ---
def signal_handler(sig, frame):
    print("\nCtrl+C detected.")
    # Save the Q-table
    agent.save_q_table(MODEL_PATH)
    print(f"Q-table saved to {MODEL_PATH}")

    # Save the latest report data
    if report_data:
        report_df = pd.DataFrame(report_data)
        header = not os.path.exists(REPORT_PATH)
        report_df.to_csv(REPORT_PATH, mode='a', header=header, index=False)
        print(f"Report data saved to {REPORT_PATH}")

    env.close()
    print("Exiting Training.")
    exit(0)

signal.signal(signal.SIGINT, signal_handler)

# --- Resume Training ---
start_episode = 0
if os.path.exists(MODEL_PATH):
    print(f"Existing model found at: {MODEL_PATH}. Resuming training.")
    agent.load_q_table(MODEL_PATH)
    if os.path.exists(REPORT_PATH):
        report_df = pd.read_csv(REPORT_PATH)
        if not report_df.empty:
            start_episode = report_df['Episode'].iloc[-1] + 1
            agent.epsilon = max(MIN_EPSILON, EPSILON * (EPSILON_DECAY ** start_episode))
            print(f"Resuming from episode {start_episode} with epsilon {agent.epsilon:.4f}")

# --- Training Loop ---
print("Starting SARSA training...")
report_data = []

for episode in range(start_episode, TOTAL_EPISODES):
    obs, info = env.reset()
    z_rot = env.get_object_z_rotation()
    state = agent.discretize_state(z_rot)
    action = agent.choose_action(state)
    
    total_reward = 0
    done = False
    step = 0

    while not done and step < MAX_STEPS_PER_EPISODE:
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        next_z_rot = env.get_object_z_rotation()
        next_state = agent.discretize_state(next_z_rot)
        next_action = agent.choose_action(next_state)
        
        agent.update(state, action, reward, next_state, next_action)
        
        state, action = next_state, next_action
        total_reward += reward
        step += 1
        done = terminated or truncated

    agent.decay_epsilon()
    
    print(f"Episode: {episode+1}/{TOTAL_EPISODES} | Steps: {step} | Reward: {total_reward:.2f} | Epsilon: {agent.epsilon:.4f}")
    
    report_data.append({'Episode': episode, 'Epsilon': agent.epsilon, 'Reward': total_reward})
    
    if (episode + 1) % 10 == 0 or episode == TOTAL_EPISODES - 1:
        report_df = pd.DataFrame(report_data)
        header = not os.path.exists(REPORT_PATH) or (start_episode == 0 and episode < 10)
        report_df.to_csv(REPORT_PATH, mode='a', header=header, index=False)
        report_data = []
        
        agent.save_q_table(MODEL_PATH)
        print(f"Model and report saved at episode {episode+1}")

# --- Final Cleanup ---
env.close()
print("Training finished.")