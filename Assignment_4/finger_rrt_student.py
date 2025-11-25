# finger_rrt.py

import os, sys, numpy as np
import mujoco.viewer as mjv
import mujoco
import random
import time
import math

# --- IMPORT THE REAL SIMULATION CLASS ---
from simulation import Simulation 

# --- CONSTANTS AND HARDCODED POSE ---
MODEL_PATH = "scene.xml"

ARM_JOINT_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", 
                   "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HAND_JOINT_NAMES = [
    "1", "0", "2", "3",    # Finger 1 (Index)
    "5", "4", "6", "7",    # Finger 2 (Middle)
    "9", "8", "10", "11",  # Finger 3 (Ring)
    "12", "13", "14", "15" # Thumb
]
HAND_JOINT_COUNT = len(HAND_JOINT_NAMES)

OBJECT_BODY_NAME = "obj1" 

# Mapping of a FINGER NAME to its site name, body name, and joint names.
FINGER_MAPPING = {
    'index': {
        'site_name': "fingertip1_site", 
        'body_name': "fingertip", 
        'joint_names': ["1", "0", "2", "3"] 
    },
    'middle': { 
        'site_name': "fingertip2_site", 
        'body_name': "fingertip_2", 
        'joint_names': ["5", "4", "6", "7"]
    },
    'ring': { 
        'site_name': "fingertip3_site", 
        'body_name': "fingertip_3", 
        'joint_names': ["9", "8", "10", "11"]
    },
    'thumb': {
        'site_name': "thumb_fingertip", 
        'body_name': "thumb_fingertip", 
        'joint_names': ["12", "13", "14", "15"]
    }
}
ALL_FINGER_NAMES = list(FINGER_MAPPING.keys())

FINGERTIP_BODY_NAMES = [m['body_name'] for m in FINGER_MAPPING.values()]
FINGERTIP_SITE_NAMES = [m['site_name'] for m in FINGER_MAPPING.values()]

PALM_BODY_NAME = "palm_lower"


# HARDCODED STATIC POSE DATA (Unchanged)
Q_ARM_PALM_UP = np.array([
    1.9124011, -1.40915355, -2.22703827, -1.09140087, -1.57020288, -1.91239219
])

PROB = 0.1  # Probability of IK-biased sampling

# --- RRT HELPER FUNCTIONS (Modified) ---

def steer(q_from, q_to, step):
    d = q_to - q_from
    L = np.linalg.norm(d)
    return q_to.copy() if L < 1e-9 else (q_from + d * min(step / L, 1.0))

# --- NEW IK SAMPLER FUNCTION (Updated to use active joints/sites and q_base_hand) ---

def sample_ik_biased(sim, data_for_collision, q_hand_min, q_hand_max,
                     hand_joint_ids, arm_joint_ids, q_arm_static,
                     active_hand_dof_ids, non_active_hand_joint_indices,
                     fingertip_site_ids, target_positions,
                     q_base_hand, # Pass in the base Q (e.g., qnear) for fixed joints
                     ik_bias_prob=PROB, ik_step_size=0.1, ik_n_iter=20):
    """
    Samples a joint configuration, either uniformly or biased toward 
    a task-space goal using Inverse Kinematics. Non-active joints are fixed 
    to their position in q_base_hand.
    """
    
    q_current_hand = q_base_hand.copy()

    # 1. Start from a random, but valid, current hand joint position for IK
    # Randomize only the active joints' start positions, or use the base pos
    if random.random() < ik_bias_prob and len(active_hand_dof_ids) > 0:
        # --- IK-Biased Sampling ---
        
        # Initialize q_start_hand from q_base_hand (to keep non-active joints fixed)
        q_start_hand = q_base_hand.copy()
        
        # Randomize the active joints' starting position
        for i, dof_id in enumerate(active_hand_dof_ids):
            jid = sim.model.dof_jntid[dof_id]
            # Find the index of this joint in the full HAND_JOINT_NAMES list
            j_idx = np.where(hand_joint_ids == jid)[0][0] 
            
            j_min = q_hand_min[j_idx]
            j_max = q_hand_max[j_idx]
            
            # Sample position for this active joint
            q_start_hand[j_idx] = j_min + (j_max - j_min) * random.random()
        
        # 2. Set the collision data's qpos with the static arm pose and sampled hand pose
        for i, jid in enumerate(arm_joint_ids):
            qpos_addr = sim.model.jnt_qposadr[jid]
            data_for_collision.qpos[qpos_addr] = q_arm_static[i]
        for i, jid in enumerate(hand_joint_ids):
            qpos_addr = sim.model.jnt_qposadr[jid]
            data_for_collision.qpos[qpos_addr] = q_start_hand[i]
            
        # 3. Setup IK (Combined position control for multiple sites)
        ik_solver_n = len(fingertip_site_ids) * 3 
        ik_jac = np.zeros((ik_solver_n, sim.model.nv))
        ik_err = np.zeros(ik_solver_n)
        
        # 4. Perform IK iterations
        for _ in range(ik_n_iter):
            mujoco.mj_forward(sim.model, data_for_collision)
            
            # Populate Jacobian and error vector
            for i, site_id in enumerate(fingertip_site_ids):
                site_pos = data_for_collision.site_xpos[site_id]
                target_pos = target_positions[i]
                
                # Position error (desired - current)
                err = target_pos - site_pos
                ik_err[i*3 : i*3 + 3] = err
                
                # Position Jacobian
                mujoco.mj_jacSite(sim.model, data_for_collision, 
                                  ik_jac[i*3 : i*3 + 3, :], None, site_id)

            # Only consider the ACTIVE hand joint DOFs for the IK solution
            ik_jac_active = ik_jac[:, active_hand_dof_ids]
            
            # Stop if error is small enough
            if np.linalg.norm(ik_err) < 0.01:
                break
                
            # Compute a scaled step using the pseudo-inverse (DLS)
            try:
                reg = 1e-3 
                damped_j_inv = ik_jac_active.T @ np.linalg.inv(ik_jac_active @ ik_jac_active.T + reg * np.eye(ik_jac_active.shape[0]))
                dq = damped_j_inv @ ik_err
            except np.linalg.LinAlgError:
                dq = np.linalg.pinv(ik_jac_active) @ ik_err

            # Scale the step and apply to qpos
            dq_scaled = dq * ik_step_size 
            
            # Apply the step ONLY to the active DOFs
            for i, dof_id in enumerate(active_hand_dof_ids):
                data_for_collision.qpos[sim.model.dof_jntid[dof_id]] += dq_scaled[i]
                
            # Clamp joint positions to limits (for all joints)
            for i, jid in enumerate(hand_joint_ids):
                qpos_addr = sim.model.jnt_qposadr[jid]
                data_for_collision.qpos[qpos_addr] = np.clip(
                    data_for_collision.qpos[qpos_addr], q_hand_min[i], q_hand_max[i]
                )
                
        # Return the resulting joint configuration (the hand part only)
        q_new_hand = np.zeros(HAND_JOINT_COUNT)
        for i, jid in enumerate(hand_joint_ids):
            qpos_addr = sim.model.jnt_qposadr[jid]
            q_new_hand[i] = data_for_collision.qpos[qpos_addr]
            
        return q_new_hand

    else:
        # --- Uniform Sampling (Fallback) ---
        # Only randomize active joints
        q_uniform_hand = q_base_hand.copy()
        
        for i, dof_id in enumerate(active_hand_dof_ids):
            jid = sim.model.dof_jntid[dof_id]
            j_idx = np.where(hand_joint_ids == jid)[0][0] 
            
            j_min = q_hand_min[j_idx]
            j_max = q_hand_max[j_idx]
            q_uniform_hand[j_idx] = j_min + (j_max - j_min) * random.random()
            
        return q_uniform_hand

# --- COLLISION FILTERING (Unchanged) ---

def is_valid_hand_config(sim, model, data_for_collision, hand_joint_ids, q_hand, 
                         arm_joint_ids, q_arm_static, 
                         obj_body_id, fingertip_body_ids) -> bool:
    """
    Checks for collisions.
    ONLY allows fingertip-object contacts. All other contacts (palm-object, 
    arm-object, self-collisions, etc.) will return False.
    """
    
    # 1. Set the configuration (as before)
    for i, jid in enumerate(arm_joint_ids):
        qpos_addr = model.jnt_qposadr[jid]
        data_for_collision.qpos[qpos_addr] = q_arm_static[i]
        
    for i, jid in enumerate(hand_joint_ids):
        qpos_addr = model.jnt_qposadr[jid]
        data_for_collision.qpos[qpos_addr] = q_hand[i]
        
    # 2. Compute collisions
    mujoco.mj_forward(model, data_for_collision)
    mujoco.mj_collision(model, data_for_collision)

    # 3. Check contacts
    if data_for_collision.ncon == 0:
        return True # No contacts is always valid
    else:
        # Loop through all found contacts
        for i in range(data_for_collision.ncon):
            contact = data_for_collision.contact[i]
            body1_id = model.geom_bodyid[contact.geom1]
            body2_id = model.geom_bodyid[contact.geom2]
            
            # Is this contact between an active fingertip
            is_fingertip_contact = (body1_id in fingertip_body_ids) or (body2_id in fingertip_body_ids)

            if is_fingertip_contact:
                return False 
    return True

# --- HAND RRT PLANNER (Updated to maintain fixed joints) ---

def rrt_plan_hand(sim, q_hand_start, 
                  q_hand_min, q_hand_max,
                  q_arm_static, obj_body_id, 
                  active_fingertip_body_ids, active_fingertip_site_ids, active_hand_dof_ids,
                  non_active_hand_joint_indices,
                  target_positions,
                  step=0.01, iters=100000, pos_tol=0.015):
    """
    RRT planning for the hand/finger joints with a task-space goal (target positions),
    only considering a subset of active joints/sites.
    """
    model = sim.model
    data_for_collision = mujoco.MjData(model)
    
    arm_joint_ids = sim.arm_joint_ids
    hand_joint_ids = sim.hand_joint_ids

    print(f"RRT Hand Planning: {HAND_JOINT_COUNT} total dimensions, {len(active_hand_dof_ids)} active DOFs, {iters} iterations.")
    print(f"Goal is {len(active_fingertip_site_ids)} fingertip sites reaching task-space goal within {pos_tol}m.")

    # Your assignment code goes here.
    #
    # You need to implement the RRT algorithm to find a path from 
    # q_hand_start to a configuration where the active fingertips 
    # (active_fingertip_site_ids) reach their corresponding 
    # target_positions within 'pos_tol'.
    #
    # Helper function to check goal (you can nest this inside):
    # def check_goal_achieved(q_hand_test, data_test) -> float:
    #   ... (computes max error for active sites) ...
    #
    # Remember to:
    # 1. Initialize the tree (e.g., nodes = [q_hand_start], parents = [-1]).
    # 2. Set up the collision data (e.g., static arm pose, object pose).
    # 3. Loop for 'iters' iterations:
    #    a. Sample a configuration 'qs'. Use sample_ik_biased().
    #       - You'll need to pick a q_base for this (e.g., random.choice(nodes)).
    #    b. Find the nearest neighbor 'qnear' in the tree to 'qs'.
    #    c. Steer from 'qnear' to 'qs' to get 'qnew' (use steer()).
    #    d. Clip 'qnew' to joint limits.
    #    e. CRITICAL: Enforce fixed joints: 
    #       qnew[non_active_hand_joint_indices] = qnear[non_active_hand_joint_indices]
    #    f. Check if 'qnew' is valid (use is_valid_hand_config()).
    #    g. If valid:
    #       i.   Add 'qnew' to the tree (nodes.append, parents.append).
    #       ii.  Check if 'qnew' achieves the goal (use your check_goal_achieved helper).
    #       iii. If goal achieved, reconstruct the path from 'parents' and return it.
    #
    # 4. If the loop finishes without finding a path, return None.


    print("RRT planner not implemented. Returning None.")
    return None

def smooth_path(path, sim, q_hand_min, q_hand_max,
                q_arm_static, obj_body_id, 
                active_fingertip_body_ids,
                non_active_hand_joint_indices):
    """
    Optional: Smooths and/or interpolates the raw RRT path.
    """
    if path is None:
        return None

    print("Path smoothing/interpolation not implemented. Returning raw path.")

    # Your assignment code could go here.
    #
    # To do this, you'll need a collision-checking setup, similar to the RRT.
    # model = sim.model
    # data_for_collision = mujoco.MjData(model)
    # arm_joint_ids = sim.arm_joint_ids
    # hand_joint_ids = sim.hand_joint_ids
    #
    # ... (set static object/arm pose in data_for_collision) ...
    #
    # You might want to implement:
    # 1.  Path Shortcutting:
    #     - Pick two random indices (i, j) in the path.
    #     - Check if a direct line between path[i] and path[j] is collision-free.
    #       (This requires checking multiple points along the line using is_valid_hand_config).
    #     - If it is, you can remove all nodes between i and j.
    #     - Repeat this N times.
    #
    # 2.  Path Interpolation (Densification):
    #     - The RRT path might have large steps.
    #     - Create a new, denser path.
    #     - For each segment (path[k], path[k+1]):
    #         - Generate N intermediate points using linear interpolation (e.g., np.linspace).
    #         - Check EACH intermediate point for collisions (is_valid_hand_config).
    #         - If any point is in collision, you might discard the segment or 
    #           just use the original, less-dense points.
    #
    # 3.  B-Spline Smoothing:
    #     - Fit a B-Spline to the path waypoints.
    #     - Sample points from the spline to create a new path.
    #     - Check all sampled points for collisions.
    #
    # Remember to handle non-active joints: interpolated/smoothed points
    # should still respect the fixed values for non_active_hand_joint_indices.
    #
    # For now, we just return the original path.

    return path

def plan_path_segment(sim, q_hand_start, fingers_to_move, goal_offsets, q_arm_static, full_hand_joint_ids, q_hand_min, q_hand_max):
    """
    Plans a single segment of the hand's motion.
    
    Args:
        sim: The simulation object.
        q_hand_start: The starting joint configuration for this segment.
        fingers_to_move: A list of finger names to be used in this plan.
        goal_offsets: A dictionary mapping finger names to their XYZ goal offsets from the object center.
        ... other necessary parameters ...
    
    Returns:
        The calculated path as a numpy array, or None if planning fails.
    """
    model = sim.model
    obj_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY_NAME)
    
    print(f"\n--- Planning Segment for Fingers: {fingers_to_move} ---")

    # --- Setup specific to this segment ---
    active_site_names = [FINGER_MAPPING[f]['site_name'] for f in fingers_to_move]
    active_body_names = [FINGER_MAPPING[f]['body_name'] for f in fingers_to_move]
    active_joint_names = [j for f in fingers_to_move for j in FINGER_MAPPING[f]['joint_names']]
    
    active_fingertip_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in active_body_names]
    active_fingertip_site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in active_site_names]

    active_hand_joint_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in active_joint_names])
    active_hand_joint_ids = active_hand_joint_ids[active_hand_joint_ids != -1]
    active_hand_dof_ids = np.array([model.jnt_dofadr[jid] for jid in active_hand_joint_ids])
    
    non_active_joint_names = [j for j in HAND_JOINT_NAMES if j not in active_joint_names]
    non_active_hand_joint_ids_all = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in non_active_joint_names]
    valid_non_active_joint_ids = [jid for jid in non_active_hand_joint_ids_all if jid != -1]
    
    non_active_hand_joint_indices = []
    for jid in valid_non_active_joint_ids:
        idx = np.flatnonzero(full_hand_joint_ids == jid)
        if len(idx) > 0:
            non_active_hand_joint_indices.append(idx[0])

    # --- Define Task-Space Goal for this segment ---
    obj_xpos = sim.data.xpos[obj_body_id].copy()
    obj_xmat = sim.data.xmat[obj_body_id].reshape(3, 3)
    
    target_positions_for_active_sites = []
    for f_name in fingers_to_move:
        offset = goal_offsets.get(f_name)
        if offset is None:
            print(f"Warning: No goal offset defined for finger '{f_name}' in this segment.")
            continue
        target_positions_for_active_sites.append(obj_xpos + obj_xmat @ np.array(offset))

    # If no valid goals were created, we cannot plan. Abort this segment.
    if not target_positions_for_active_sites:
        print("Error: No valid goal positions were generated for this segment. Skipping.")
        return None
    # -----------------------

    print(f"Start Pose: {q_hand_start}")
    print(f"Goal Positions:\n{np.array(target_positions_for_active_sites)}")

    # --- Planning ---
    raw_path = rrt_plan_hand(sim, q_hand_start, q_hand_min, q_hand_max,
                         q_arm_static, obj_body_id, 
                         active_fingertip_body_ids, active_fingertip_site_ids, active_hand_dof_ids,
                         non_active_hand_joint_indices,
                         target_positions_for_active_sites)
    
    # --- Smoothing (Placeholder) ---
    smoothed_path = smooth_path(
        raw_path, sim, q_hand_min, q_hand_max,
        q_arm_static, obj_body_id, 
        active_fingertip_body_ids,
        non_active_hand_joint_indices
    )

    return smoothed_path

# --- DRIVER (Main function updated to choose fingers) ---

def main():
    # --- Initial Setup ---
    OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(OUT_DIR, exist_ok=True)
    
    sim = Simulation(MODEL_PATH) 
    sim.load() 
    model = sim.model
    
    sim.ids_by_name(ARM_JOINT_NAMES, mujoco.mjtObj.mjOBJ_JOINT, 'arm')
    sim.actuators_for_joints('arm')
    
    full_hand_joint_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in HAND_JOINT_NAMES])
    sim.hand_joint_ids = full_hand_joint_ids 
    
    if -1 in full_hand_joint_ids:
        print("\nFATAL: One or more joints in HAND_JOINT_NAMES were not found in the model.")
        return

    q_hand_min = model.jnt_range[full_hand_joint_ids, 0]
    q_hand_max = model.jnt_range[full_hand_joint_ids, 1]

    # --- Set Initial Arm and Object Pose ---
    print("Setting RRT starting state (Arm/Object placed)...")
    q_arm_static = Q_ARM_PALM_UP.copy()
    q_open_angles = np.zeros(HAND_JOINT_COUNT) 
    
    sim.set_joint_positions(sim.arm_joint_ids, q_arm_static)
    sim.set_joint_positions(full_hand_joint_ids, q_open_angles)
    sim._set_ctrl_arm_qdes(q_arm_static) 
    
    mujoco.mj_forward(model, sim.data) 
    
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id < 0: raise RuntimeError(f"Site not found: attachment_site")

    palm_surface_pos = sim.data.site_xpos[site_id].copy()
    object_start_pos = palm_surface_pos + np.array([0.0, 0.0, 0.08])
    
    obj_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY_NAME)
    obj_jnt_adr = model.body_jntadr[obj_body_id]
    obj_qpos_adr = model.jnt_qposadr[obj_jnt_adr]

    sim.data.qpos[obj_qpos_adr : obj_qpos_adr + 3] = object_start_pos
    sim.data.qpos[obj_qpos_adr + 3 : obj_qpos_adr + 7] = [1, 0, 0, 0] 

    temp_data = mujoco.MjData(model)
    temp_data.qpos[:] = sim.data.qpos.copy() 
    
    for _ in range(150): 
        temp_data.ctrl[sim.arm_act_ids] = q_arm_static
        mujoco.mj_step(model, temp_data)
        
    sim.data.qpos[:] = temp_data.qpos[:]
    mujoco.mj_forward(model, sim.data)
    print("Initial state established (Arm/Object settled).")

    # --- SEQUENTIAL PLANNING ---
    all_paths = []
    current_q_start = sim.q_slice(full_hand_joint_ids)

    # === SEGMENT 1: Plan for the THUMB (4D Search) ===
    print("\nStarting SEGMENT 1: THUMB")
    fingers_segment_1 = ['thumb']
    goals_segment_1 = {
        'thumb': [-0.04, 0, 0], 
    }
    path1 = plan_path_segment(sim, current_q_start, fingers_segment_1, goals_segment_1, 
                              q_arm_static, full_hand_joint_ids, q_hand_min, q_hand_max)

    if path1 is not None:
        all_paths.append(path1)
        # CRITICAL: Update the start for the next segment
        current_q_start = path1[-1] 
    else:
        print("Planning for Segment 1 (Thumb) failed. Aborting.")
        return

    # === SEGMENT 2: Plan for the INDEX finger (4D Search) ===
    print("\nStarting SEGMENT 2: INDEX")
    fingers_segment_2 = ['index'] 
    goals_segment_2 = {
        'index':  [0.0, -0.04, 0.0], 
    }
    
    # Use the *end* of path1 as the *start* for path2
    path2 = plan_path_segment(sim, current_q_start, fingers_segment_2, goals_segment_2, 
                              q_arm_static, full_hand_joint_ids, q_hand_min, q_hand_max)
    
    if path2 is not None:
        # Append the second path, skipping the first frame to avoid a pause
        all_paths.append(path2[1:])
        current_q_start = path2[-1] # <-- Update for the next segment
    else:
        print("Planning for Segment 2 (Index) failed. Executing first part only.")

    # === SEGMENT 3: Plan for the MIDDLE finger (4D Search) ===
    print("\nStarting SEGMENT 3: MIDDLE")
    fingers_segment_3 = ['middle'] 
    goals_segment_3 = {
        'middle':  [0.04, 0.0, 0.0], 
    }
    
    # Use the *end* of path2 as the *start* for path3
    path3 = plan_path_segment(sim, current_q_start, fingers_segment_3, goals_segment_3, 
                              q_arm_static, full_hand_joint_ids, q_hand_min, q_hand_max)
    
    if path3 is not None:
        # Append the second path, skipping the first frame to avoid a pause
        all_paths.append(path3[1:])
        current_q_start = path3[-1] # <-- Update for the next segment (if you add one)
    else:
        print("Planning for Segment 3 (Middle) failed. Executing previous parts only.")

    # === SEGMENT 4: Plan for the RING finger (4D Search) ===
    print("\nStarting SEGMENT 3: RING")
    fingers_segment_4 = ['ring'] 
    goals_segment_4 = {
        'ring':  [0.0, 0.04, 0.0], 
    }
    
    # Use the *end* of path2 as the *start* for path3
    path4 = plan_path_segment(sim, current_q_start, fingers_segment_4, goals_segment_4, 
                              q_arm_static, full_hand_joint_ids, q_hand_min, q_hand_max)
    
    if path3 is not None:
        # Append the second path, skipping the first frame to avoid a pause
        all_paths.append(path4[1:])
        current_q_start = path4[-1] # <-- Update for the next segment (if you add one)
    else:
        print("Planning for Segment 4 (ring) failed. Executing previous parts only.")

    # --- Combine paths into a single trajectory ---
    if not all_paths:
        print("No paths were successfully planned.")
        return
        
    full_path = np.vstack(all_paths)

    # --- Execution ---
    sim.actuators_for_joints('hand')
    hand_act_ids = sim.hand_act_ids

    with mjv.launch_passive(model, sim.data) as viewer:
        if full_path is not None and len(full_path) > 0:
            print(f"\nExecuting combined path with {len(full_path)} waypoints!")
            
            for q_hand_target in full_path:
                if not viewer.is_running():
                    break
                
                steps_per_waypoint = 10 
                for _ in range(steps_per_waypoint):
                    if not viewer.is_running():
                        break
                    
                    sim._set_ctrl_arm_qdes(q_arm_static)
                    for i, act_id in enumerate(hand_act_ids):
                        sim.data.ctrl[act_id] = q_hand_target[i]

                    mujoco.mj_step(model, sim.data)
                    viewer.sync()
            
            print("\nPath finished. Holding final pose.")
            final_q_hand = full_path[-1]
            while viewer.is_running():
                sim._set_ctrl_arm_qdes(q_arm_static)
                for i, act_id in enumerate(hand_act_ids):
                    sim.data.ctrl[act_id] = final_q_hand[i]
                mujoco.mj_step(model, sim.data)
                viewer.sync()
                
        else:
            print("RRT failed. Showing established initial configuration.")
            while viewer.is_running():
                sim._set_ctrl_arm_qdes(q_arm_static)
                mujoco.mj_step(model, sim.data)
                viewer.sync()

if __name__ == "__main__":
    main()