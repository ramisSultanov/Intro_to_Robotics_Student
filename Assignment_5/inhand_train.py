# inhand_train.py (SARSA version with plotting)
import os
import numpy as np
import time
import csv
from inhand_env import CanRotateEnv 
from agent import SARSAAgent

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Matplotlib not found. Skipping plot generation. Please install it with 'pip install matplotlib' to generate reward plots.")

# Directory to save models
log_dir = "Assignment_5/sarsa_logs/"
os.makedirs(log_dir, exist_ok=True)

# --- Configuration ---
NUM_EPISODES = 500
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.99
EXPLORATION_RATE = 1.0
EXPLORATION_DECAY = 0.999
MIN_EXPLORATION_RATE = 0.01
STATE_SPACE_SIZE = 12 # Discretized yaw of the object
ACTION_SPACE_SIZE = 4  # Number of discrete actions

# --- Initialize the Environment ---
env = CanRotateEnv(render_mode="headless")
print(f"Observation space: {env.observation_space.shape}")
print(f"Action space: {env.action_space.shape}")

# --- Initialize your Agent ---
agent = SARSAAgent(
    state_space_size=STATE_SPACE_SIZE,
    action_space_size=ACTION_SPACE_SIZE,
    learning_rate=LEARNING_RATE,
    discount_factor=DISCOUNT_FACTOR,
    exploration_rate=EXPLORATION_RATE,
    exploration_decay=EXPLORATION_DECAY,
    min_exploration_rate=MIN_EXPLORATION_RATE
)

# --- Resume Training Setup ---
model_path = os.path.join(log_dir, "q_table_final.json")
rewards_csv_path = os.path.join(log_dir, "episode_rewards.csv")
episode_data = []
start_episode = 0

if os.path.exists(model_path):
    print(f"Found existing model at {model_path}. Loading...")
    agent.load(model_path)
    print("Model loaded successfully. Checking for previous training data...")

    if os.path.exists(rewards_csv_path):
        try:
            with open(rewards_csv_path, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Convert row values from string to appropriate types
                    row['Episode'] = int(row['Episode'])
                    row['Total Reward'] = float(row['Total Reward'])
                    row['Epsilon'] = float(row['Epsilon'])
                    row['Rotation Reward'] = float(row['Rotation Reward'])
                    row['Survival Reward'] = float(row['Survival Reward'])
                    row['Contact Reward'] = float(row['Contact Reward'])
                    episode_data.append(row)
            
            if episode_data:
                last_episode_data = episode_data[-1]
                start_episode = last_episode_data['Episode']
                agent.epsilon = last_episode_data['Epsilon']
                print(f"Resuming training from episode {start_episode + 1}.")
            else:
                print("Reward file is empty. Starting from episode 1.")
        except (IOError, csv.Error, KeyError) as e:
            print(f"Error reading rewards CSV: {e}. Starting a new session.")
            episode_data = []
            start_episode = 0
    else:
        print("No reward history found. Starting a new training session.")
else:
    print("No existing model found. Starting a new training session.")


print("Starting training...")

# --- SARSA Training Loop ---
training_start_time = time.time() # Record start time
try:
    for episode in range(start_episode, NUM_EPISODES):
        obs, info = env.reset()
        state = agent.get_state(obs)
        action_index = agent.get_action(state)
        
        terminated = False
        truncated = False
        total_reward = 0
        total_rotation_reward = 0
        total_survival_reward = 0
        total_contact_reward = 0
        
        while not terminated and not truncated:
            action_vector = agent.get_action_vector(action_index)
            next_obs, reward, terminated, truncated, info = env.step(action_vector)
            total_reward += reward
            if info:
                total_rotation_reward += info.get("rotation", 0)
                total_survival_reward += info.get("survival", 0)
                total_contact_reward += info.get("contact", 0)

            next_state = agent.get_state(next_obs)
            next_action_index = agent.get_action(next_state)
            agent.learn(state, action_index, reward, next_state, next_action_index)
            state = next_state
            action_index = next_action_index

        episode_data.append({
            "Episode": episode + 1,
            "Total Reward": total_reward,
            "Epsilon": agent.epsilon,
            "Rotation Reward": total_rotation_reward,
            "Survival Reward": total_survival_reward,
            "Contact Reward": total_contact_reward
        })

        if (episode + 1) % 1 == 0:
            elapsed_seconds = time.time() - training_start_time
            elapsed_formatted = time.strftime('%H:%M:%S', time.gmtime(elapsed_seconds))
            print(
                f"Episode {episode + 1}/{NUM_EPISODES} | "
                f"Time: {elapsed_formatted} | "
                f"Total: {total_reward:6.2f} | "
                f"Rotation: {total_rotation_reward:6.2f} | "
                f"Survival: {total_survival_reward:6.2f} | "
                f"Contact: {total_contact_reward:6.2f} | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

        if (episode + 1) % 500 == 0:
            print(f"\nSaving checkpoint at episode {episode + 1}...")
            save_path = os.path.join(log_dir, f"q_table_episode_{episode + 1}.json")
            agent.save(save_path)
            print(f"Q-table saved to {save_path}")
except KeyboardInterrupt:
    print("\n\nTraining interrupted by user. Saving final model and results...")

# --- Final save and cleanup ---
print("\nCleaning up and saving...")
final_save_path = os.path.join(log_dir, "q_table_final.json")
agent.save(final_save_path)
env.close()
print(f"Training finished. Final Q-table saved to {final_save_path}")

# --- Save Rewards and Generate Plot ---
# Save rewards to CSV
with open(rewards_csv_path, 'w', newline='') as f:
    if episode_data:
        # Make sure the fieldnames are in a consistent order
        fieldnames = ["Episode", "Total Reward", "Epsilon", "Rotation Reward", "Survival Reward", "Contact Reward"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(episode_data)
print(f"Episode rewards saved to {rewards_csv_path}")

# Generate and save plot
if MATPLOTLIB_AVAILABLE and episode_data:
    # Extract data for plotting
    episodes = [d['Episode'] for d in episode_data]
    total_rewards = [d['Total Reward'] for d in episode_data]
    rotation_rewards = [d['Rotation Reward'] for d in episode_data]
    survival_rewards = [d['Survival Reward'] for d in episode_data]
    contact_rewards = [d['Contact Reward'] for d in episode_data]

    plt.figure(figsize=(14, 8))

    # Plot each component
    plt.plot(episodes, total_rewards, label='Total Reward', linewidth=2, color='black')
    plt.plot(episodes, contact_rewards, label='Contact Reward', linestyle='--', alpha=0.8)
    plt.plot(episodes, rotation_rewards, label='Rotation Reward', linestyle='--', alpha=0.8)
    plt.plot(episodes, survival_rewards, label='Survival Reward', linestyle='--', alpha=0.8)

    # Calculate and plot a moving average for Total Reward
    window_size = 50
    if len(total_rewards) >= window_size:
        moving_avg = np.convolve(total_rewards, np.ones(window_size)/window_size, mode='valid')
        plt.plot(episodes[window_size-1:], moving_avg, color='red', linewidth=2, label=f'{window_size}-Episode Moving Average (Total)')

    plt.title('Training History: Reward Components per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join(log_dir, "reward_history.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Reward history plot saved to {plot_path}")