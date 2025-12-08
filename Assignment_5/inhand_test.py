import os
import numpy as np
import time
from inhand_env import CanRotateEnv
from agent import SARSAAgent

# --- Configuration ---
LOG_DIR = "sarsa_logs/"
MODEL_PATH = os.path.join(LOG_DIR, "q_table.npy")
N_STATES = 36 # Must match training
N_ACTIONS = 4 # Must match training

def main():
    print("--- Starting Evaluation ---")

    # --- 1. Initialize Environment and Agent ---
    env = CanRotateEnv(render_mode="human")
    agent = SARSAAgent(n_states=N_STATES, n_actions=N_ACTIONS, epsilon=0)

    # --- 2. Load the Trained Q-table ---
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Please run inhand_train.py first.")
        return
    
    agent.load_q_table(MODEL_PATH)
    print("Trained Q-table loaded successfully.")

    # --- 3. Run Evaluation Episode ---
    obs, info = env.reset()
    
    initial_z_rot = env.get_object_z_rotation()
    max_rotation_achieved = 0.0
    
    print("\nStarting evaluation loop. Press Ctrl+C in the terminal to stop.")
    print(f"Initial Z-Rotation: {initial_z_rot:.2f}°")
    
    try:
        for step in range(2000): 
            z_rot = env.get_object_z_rotation()
            state = agent.discretize_state(z_rot)
            action = agent.choose_action(state)
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            current_z_rot = env.get_object_z_rotation()
            total_rotation = abs(current_z_rot - initial_z_rot)
            max_rotation_achieved = max(max_rotation_achieved, total_rotation)

            if step % 30 == 0:
                 print(f"Step: {step} | Current Z-Rot: {current_z_rot:.2f}° | Max Rotation So Far: {max_rotation_achieved:.2f}°")

            if terminated or truncated:
                print("\nEpisode finished.")
                break
            
            time.sleep(1 / 60)

    except KeyboardInterrupt:
        print("\nEvaluation stopped by user.")
    finally:
        print("\n--- Evaluation Summary ---")
        print(f"Maximum rotation achieved: {max_rotation_achieved:.2f} degrees")
        
        env.close()

if __name__ == "__main__":
    main()