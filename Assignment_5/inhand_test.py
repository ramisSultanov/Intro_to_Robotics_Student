# inhand_test.py (SARSA version with evaluation modes)
import time
import os
import argparse
import numpy as np
from inhand_env import CanRotateEnv
from agent import SARSAAgent
import mujoco

# --- Configuration ---
LOG_DIR = "sarsa_agent_logs/"
MODEL_PATH = os.path.join(LOG_DIR, "q_table_final.json")
STATE_SPACE_SIZE = 12
ACTION_SPACE_SIZE = 4

def get_yaw_degrees(obs):
    """Calculates the yaw of the object in degrees from an observation."""
    object_pose = obs[-7:]
    orientation_quat = object_pose[3:]
    # w, x, y, z
    q = np.array([orientation_quat[3], orientation_quat[0], orientation_quat[1], orientation_quat[2]])
    # yaw
    yaw = np.arctan2(2.0 * (q[1] * q[2] + q[0] * q[3]), q[0] * q[0] + q[1] * q[1] - q[2] * q[2] - q[3] * q[3])
    # map to [0, 360]
    return np.rad2deg((yaw + np.pi) % (2 * np.pi))

def run_visual_mode(agent, episodes):
    """Runs the simulation in visual mode for a number of episodes."""
    env = CanRotateEnv(render_mode="human")
    print("\n--- Starting Visual Mode ---")
    print("The agent will run with rendering. The final rotation is reported at the end of each episode.")

    for episode in range(episodes):
        print(f"\n--- Starting Episode {episode + 1}/{episodes} ---")
        obs, info = env.reset()
        terminated, truncated, total_reward = False, False, 0
        
        while not (terminated or truncated):
            state = agent.get_state(obs)
            action_index = agent.get_action(state, deterministic=True)
            action_vector = agent.get_action_vector(action_index)
            obs, reward, terminated, truncated, info = env.step(action_vector)
            total_reward += reward
            env.render()
            time.sleep(1/60)
            
        final_rotation_degrees = get_yaw_degrees(obs)
        print(f"Episode {episode + 1} finished.")
        print(f"  Total Reward: {total_reward:.2f}")
        print(f"  Final Rotation: {final_rotation_degrees:.2f} degrees")
        
    env.close()

def run_eval_90_degree_mode(agent):
    """Runs an evaluation to measure the time to rotate the cube by 90 degrees."""
    env = CanRotateEnv(render_mode="headless")
    num_episodes = 200
    print(f"\n--- Starting 90-degree Rotation Evaluation ({num_episodes} episodes) ---")
    
    times_to_90_degrees = []
    successes = 0
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        terminated, truncated = False, False
        
        # The simulation time step is 0.002, and the control step is 0.5s for move_gripper_to_angles
        # However, the environment step is what matters here. Let's assume one env step is one control step.
        # The environment runs a physics step multiple times per env.step() call inside move_gripper_to_angles
        # The time per step is not straightforward.
        # Let's count the number of steps.
        steps_to_90 = 0
        
        for step in range(env.spec.max_episode_steps):
            steps_to_90 += 1
            current_yaw = get_yaw_degrees(obs)
            if current_yaw >= 90:
                times_to_90_degrees.append(steps_to_90)
                successes += 1
                break

            state = agent.get_state(obs)
            action_index = agent.get_action(state, deterministic=True)
            action_vector = agent.get_action_vector(action_index)
            obs, reward, terminated, truncated, info = env.step(action_vector)
            
            if terminated or truncated:
                break
        
        if (episode + 1) % 20 == 0:
            print(f"  ... finished episode {episode + 1}/{num_episodes}")

    env.close()
    
    print("\n--- Evaluation Results ---")
    success_rate = (successes / num_episodes) * 100
    print(f"Success rate for reaching 90 degrees: {success_rate:.2f}% ({successes}/{num_episodes})")
    
    if successes > 0:
        # Assuming each step takes roughly the same amount of time.
        # The actual time per step is complex due to the simulation internals.
        # Reporting average number of steps is a more direct measure.
        avg_steps = np.mean(times_to_90_degrees)
        print(f"Average number of steps to reach 90 degrees (for successful episodes): {avg_steps:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test and evaluate the SARSA agent.")
    parser.add_argument("--mode", type=str, default="visual", choices=["visual", "eval_90_degree"], help="The mode to run the test script in.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to run in visual mode.")
    args = parser.parse_args()

    # Load Agent
    agent = SARSAAgent(state_space_size=STATE_SPACE_SIZE, action_space_size=ACTION_SPACE_SIZE)
    try:
        agent.load(MODEL_PATH)
        print(f"Successfully loaded Q-table from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading Q-table: {e}")
        print("A trained model was not found. Please train the agent first by running inhand_train.py.")
        print("Running with a dummy (zeroed) Q-table.")
        agent.q_table = np.zeros((STATE_SPACE_SIZE, ACTION_SPACE_SIZE))

    # Run selected mode
    if args.mode == "visual":
        run_visual_mode(agent, args.episodes)
    elif args.mode == "eval_90_degree":
        run_eval_90_degree_mode(agent)
