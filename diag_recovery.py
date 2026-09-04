"""
Test recovery loop with various tolerances to see how closed_loop_recovery_action
actually performs and drives the robot back to target.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[0]
LIBERO_ROOT = ROOT / "external" / "LIBERO"
sys.path.insert(0, str(LIBERO_ROOT))

import libero.libero.envs
from robosuite import make

from augmentation.utils import (
    build_position_rotation_perturbation,
    perturbation_to_action,
    closed_loop_recovery_action,
    compute_curriculum_noise_magnitudes,
    orientation_error,
)
from augmentation.preprocess_gripper_boundaries import find_hard_boundaries

TASK_FILE = "data/LIBERO-datasets/libero_goal/put_the_wine_bottle_on_the_rack_demo.hdf5"
pos_mag, rot_mag = compute_curriculum_noise_magnitudes(0.0)

def resolve_bddl(dataset_type, task_name):
    import libero as _libero_pkg
    pkg_root = Path(_libero_pkg.__file__).parent
    candidates = [
        pkg_root / "libero" / "bddl_files" / dataset_type / f"{task_name}.bddl",
        pkg_root / "bddl_files" / dataset_type / f"{task_name}.bddl",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(f"Cannot find BDDL for {task_name} in {dataset_type}")

with h5py.File(TASK_FILE, "r") as f:
    env_args = json.loads(f["data"].attrs["env_args"])
    task_name = Path(TASK_FILE).stem.replace("_demo", "")
    dataset_type = Path(TASK_FILE).parent.name
    bddl_path = resolve_bddl(dataset_type, task_name)

    env_name = env_args.get("env_name", "Libero_Tabletop_Manipulation")
    env_kwargs = dict(env_args.get("env_kwargs", {}))
    env_kwargs["has_renderer"] = False
    env_kwargs["has_offscreen_renderer"] = True
    env_kwargs["camera_names"] = ["agentview"]
    env_kwargs["use_camera_obs"] = True
    env_kwargs.pop("bddl_file_name", None)
    env_kwargs.pop("env_name", None)

    env = make(env_name=env_name, bddl_file_name=bddl_path, **env_kwargs)

    for demo_key in ["demo_0", "demo_1", "demo_10"]:
        orig_states = f[f"data/{demo_key}/states"][:]
        orig_actions = f[f"data/{demo_key}/actions"][:]
        gripper_actions = orig_actions[:, 6]
        grasp_boundary = find_hard_boundaries(gripper_actions)
        t_grasp = int(grasp_boundary[0]) if grasp_boundary.size > 0 else len(orig_actions)
        t = max(0, t_grasp - 10)

        print(f"\n{'='*70}\nTesting Recovery for {demo_key} (t={t}, t_grasp={t_grasp})")

        env.reset()
        env.sim.set_state_from_flattened(orig_states[0])
        env.sim.forward()
        obs_dict = None
        for step in range(t):
            obs_dict, _, _, _ = env.step(orig_actions[step])
        if obs_dict is None:
            obs_dict = env._get_observations()

        target_ee_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32).copy()
        target_ee_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32).copy()
        orig_gripper = float(orig_actions[t, 6])

        rng = np.random.default_rng(42)
        noise_6d = build_position_rotation_perturbation(pos_mag, rot_mag, rng=rng)
        noise_7d = perturbation_to_action(noise_6d, gripper_value=orig_gripper)

        obs_dict, _, _, _ = env.step(noise_7d)

        # Test recovery with different pos_tol and rot_tol
        # Let's test pos_tol=0.001 (1mm), rot_tol=0.005
        test_pos_tol = 0.001
        test_rot_tol = 0.005

        current_ee_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        current_ee_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32)
        init_pos_err = float(np.linalg.norm(target_ee_pos - current_ee_pos))
        init_rot_err = float(np.linalg.norm(orientation_error(target_ee_quat, current_ee_quat)))
        print(f"Post-perturbation error: pos_err={init_pos_err:.6f} m, rot_err={init_rot_err:.6f} rad")

        rec_steps = 0
        while rec_steps < 30:
            current_ee_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
            current_ee_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32)
            rec_act, reached = closed_loop_recovery_action(
                target_ee_pos=target_ee_pos,
                current_ee_pos=current_ee_pos,
                target_ee_quat=target_ee_quat,
                current_ee_quat=current_ee_quat,
                gripper_value=orig_gripper,
                pos_tol=test_pos_tol,
                rot_tol=test_rot_tol,
            )
            if reached:
                print(f"Recovery target reached at step {rec_steps}!")
                break
            obs_dict, _, _, _ = env.step(rec_act)
            rec_steps += 1
            cur_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
            cur_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32)
            err_p = float(np.linalg.norm(target_ee_pos - cur_pos))
            err_r = float(np.linalg.norm(orientation_error(target_ee_quat, cur_quat)))
            print(f"  Step {rec_steps}: pos_err={err_p:.6f} m, rot_err={err_r:.6f} rad | rec_act[:3]={rec_act[:3]}")

        print(f"Total recovery steps: {rec_steps}")

    env.close()
