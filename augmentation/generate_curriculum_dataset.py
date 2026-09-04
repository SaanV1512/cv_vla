"""
Core multiprocessed pipeline for generating augmented datasets.

This script parses the expert HDF5 demonstrations and dynamically
spawns headless MuJoCo environments across available CPU cores to
inject structured physical noise, forcing out-of-distribution
recovery behavior.

WHAT CHANGED IN THIS VERSION
-----------------------------
1. Perturbation magnitude is now specified directly in physical units
   (meters for position, radians for rotation) instead of one abstract
   scalar shared across all 6 dims. This makes it easy to reason about
   and tune ("increase POS_MAG_RANGE if you still can't see the hand
   move away from the demo").
2. Recovery is now a real closed-loop P-controller that drives the
   end-effector back toward its pre-perturbation pose and STOPS when it
   actually gets there (distance-based), instead of blindly applying a
   fixed number of inverse-noise steps.
3. Rollout videos are annotated with the actual perturbation values,
   live distance-to-target during recovery, and a clear marker for the
   moment recovery succeeds and the task resumes.
4. Fixed a data-labeling bug: the noisy starting state was previously
   paired with the perturbation action itself as its "correct" action
   (i.e. "when off-course, repeat what knocked you off-course"). It is
   now paired with the action the demo actually takes next
   (orig_actions[t]), which is what teaches recovery-by-continuation.
"""
import glob
import json
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path
import imageio.v2 as imageio
import cv2

import h5py
import numpy as np
import robosuite.utils.transform_utils as T

from augmentation.utils import (
    build_position_rotation_perturbation,
    orientation_error,
    perturbation_to_action,
    interpolate_value,
    set_reproducible_seed,
)
from curriculum.scheduler import CurriculumScheduler

ROOT = Path(__file__).resolve().parents[2]
LIBERO_ROOT = ROOT / "external" / "LIBERO"

sys.path.insert(0, str(LIBERO_ROOT))

try:
    import libero.libero.envs  # noqa: F401
except ImportError:  # pragma: no cover - optional dependency for static review
    libero = None

try:
    from robosuite import make
except ImportError:  # pragma: no cover - optional dependency for static review
    make = None

# ---------------------------------------------------------------------------
# TUNABLE NOISE PARAMETERS
# ---------------------------------------------------------------------------
# These are the two knobs to turn if the perturbation still looks too small
# or too large. They ramp linearly (or per the scheduler's `schedule`) from
# the "start" value at epoch 0 to the "end" value at the final epoch, the
# same way avg_mag used to.
#
# Starting point: a few cm of translation and ~10-20 degrees of rotation is
# normally unmistakable on an agentview camera at LIBERO's table scale,
# while small enough that a P-controller (or a learned policy) can recover
# within the episode. The exact real-world displacement depends on your
# controller's action scaling (OSC_POSE output_max, etc.), which this
# script can't see directly -- treat these as a starting point and adjust
# after watching a few generated videos (see instructions).
POS_MAG_RANGE = (0.015, 0.09)   # meters: ~1.5cm (epoch 0) -> ~9cm (final epoch)
ROT_MAG_RANGE = (0.05, 0.35)    # radians: ~3deg (epoch 0) -> ~20deg (final epoch)

PERTURB_STEPS = 15              # steps used to apply the perturbation action

RECOVERY_POS_TOL = 0.01         # meters, 1cm -- "close enough" to call it recovered
RECOVERY_ROT_TOL = 0.06         # radians, ~3.4deg
RECOVERY_MAX_STEPS = 60         # safety cap so a bad draw can't loop forever
RECOVERY_GAIN_POS = 5.0
RECOVERY_GAIN_ROT = 3.0
RECOVERY_HOLD_FRAMES = 10       # extra frames to hold the "RETURNED" marker


def add_text(frame, text, color=(255, 0, 0), line=0):
    frame = frame.copy()
    cv2.putText(
        frame,
        text,
        (20, 40 + 32 * line),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )
    return frame


def resolve_bddl_path(dataset_type: str, task_name: str) -> str:
    """Resolve a LIBERO BDDL file path across common repository layouts."""
    candidates = [
        LIBERO_ROOT / "libero" / "libero" / "bddl_files" / dataset_type / f"{task_name}.bddl",
        LIBERO_ROOT / "libero" / "bddl_files" / dataset_type / f"{task_name}.bddl",
        LIBERO_ROOT / "bddl_files" / dataset_type / f"{task_name}.bddl",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def render_frame(env):
    frame = env.sim.render(width=640, height=480, camera_name="agentview")
    return np.flip(frame, axis=0)


def extract_obs_and_state(env, obs_dict):
    """Extract and format simulator state and observation dictionaries for HDF5 saving."""
    sim_state = env.sim.get_state().flatten()
    ee_pos = obs_dict["robot0_eef_pos"].copy()
    ee_quat = obs_dict["robot0_eef_quat"].copy()
    ee_ori = T.quat2axisangle(ee_quat)
    ee_states = np.hstack((ee_pos, ee_ori))
    gripper_states = obs_dict["robot0_gripper_qpos"].copy()
    joint_states = obs_dict["robot0_joint_pos"].copy()
    robot_states = np.concatenate([gripper_states, ee_pos, ee_quat])

    agentview_rgb = np.flip(obs_dict["agentview_image"], axis=(0, 1))
    if "robot0_eye_in_hand_image" in obs_dict:
        eye_in_hand_rgb = np.flip(obs_dict["robot0_eye_in_hand_image"], axis=(0, 1))
    elif "eye_in_hand_image" in obs_dict:
        eye_in_hand_rgb = np.flip(obs_dict["eye_in_hand_image"], axis=(0, 1))
    else:
        eye_in_hand_rgb = agentview_rgb.copy()

    return {
        "state": sim_state,
        "robot_state": robot_states,
        "agentview_rgb": agentview_rgb,
        "eye_in_hand_rgb": eye_in_hand_rgb,
        "gripper_states": gripper_states,
        "joint_states": joint_states,
        "ee_states": ee_states,
        "ee_pos": ee_pos,
        "ee_ori": ee_ori,
    }


def process_task(task_file, output_dir, num_augmentations=5, epoch=0, total_epochs=50):
    try:
        task_name = Path(task_file).stem.replace("_demo", "")
        dataset_type = Path(task_file).parent.name
        bddl_path = resolve_bddl_path(dataset_type, task_name)

        out_file = Path(output_dir) / Path(task_file).name
        print(f"Processing {task_name} -> {out_file}")

        with h5py.File(task_file, 'r') as f_in:
            env_args = json.loads(f_in['data'].attrs['env_args'])
            demo_keys = list(f_in['data'].keys())

            env_name = env_args.get("env_name", "Libero_Tabletop_Manipulation")

            env_kwargs = dict(env_args.get("env_kwargs", {}))
            env_kwargs["has_renderer"] = False
            env_kwargs["has_offscreen_renderer"] = True
            env_kwargs["camera_names"] = ["agentview", "robot0_eye_in_hand"]
            env_kwargs["use_camera_obs"] = True
            env_kwargs.pop("bddl_file_name", None)
            env_kwargs.pop("env_name", None)

            if make is None:
                raise ImportError("robosuite is required to generate curriculum datasets")

            env = make(
                env_name=env_name,
                bddl_file_name=bddl_path,
                **env_kwargs,
            )

            scheduler = CurriculumScheduler(total_epochs=total_epochs, initial_mag=0.1, final_mag=0.678342)
            set_reproducible_seed(0)
            progress = scheduler.progress(epoch)
            pos_mag = interpolate_value(POS_MAG_RANGE[0], POS_MAG_RANGE[1], progress)
            rot_mag = interpolate_value(ROT_MAG_RANGE[0], ROT_MAG_RANGE[1], progress)
            print("=" * 50)
            print(f"Curriculum Epoch : {epoch}  (progress={progress:.3f})")
            print(f"Position noise   : {pos_mag * 100:.1f} cm")
            print(f"Rotation noise   : {np.degrees(rot_mag):.1f} deg")
            success_count = 0

            with h5py.File(out_file, 'w') as f_out:
                data_grp = f_out.create_group('data')
                data_grp.attrs['env_args'] = json.dumps(env_args)

                new_demo_idx = 0

                for i, demo_key in enumerate(demo_keys):
                    if i % 5 == 0:
                        print(f"Processing demo {i}/{len(demo_keys)}...")

                    orig_states = f_in[f'data/{demo_key}/states'][:]
                    orig_actions = f_in[f'data/{demo_key}/actions'][:]

                    gripper_actions = orig_actions[:, 6]
                    closed_indices = np.where(gripper_actions > 0)[0]
                    if len(closed_indices) > 0:
                        t_grasp = closed_indices[0]
                    else:
                        t_grasp = len(orig_actions)

                    orig_obs_grp = f_in[f'data/{demo_key}/obs']
                    orig_rewards = f_in[f'data/{demo_key}/rewards'][:]
                    orig_dones = f_in[f'data/{demo_key}/dones'][:]
                    orig_robot_states = f_in[f'data/{demo_key}/robot_states'][:]

                    for aug_i in range(num_augmentations):
                        t_thresh = t_grasp - 5
                        if t_thresh <= 5:
                            t = 5
                        else:
                            t = scheduler.sample_timestep(epoch, 5, t_thresh)
                            print(f"Sampled timestep : {t}/{t_thresh}")

                        env.reset()
                        env.sim.set_state_from_flattened(orig_states[0])
                        env.sim.forward()
                        frames = []

                        # ---- PHASE 0: replay the demo up to timestep t -----------------
                        for step in range(t):
                            obs_dict, _, _, _ = env.step(orig_actions[step])
                            frame = add_text(render_frame(env), "REPLAYING DEMO", color=(200, 200, 200))
                            frames.append(frame)

                        # Record the pose we're about to be knocked away from -- this is
                        # the actual recovery target, not an assumption about orig_states[t].
                        pre_perturb_pos = obs_dict["robot0_eef_pos"].copy()
                        pre_perturb_quat = obs_dict["robot0_eef_quat"].copy()

                        orig_gripper = float(orig_actions[t][6])
                        noise_6d = build_position_rotation_perturbation(pos_mag, rot_mag)
                        noise_7d = perturbation_to_action(noise_6d, gripper_value=orig_gripper, action_dim=7)
                        pos_delta = noise_6d[:3]
                        rot_delta = noise_6d[3:]

                        # ---- PHASE 1: PERTURBATION --------------------------------------
                        for _ in range(PERTURB_STEPS):
                            obs_dict, reward, done, info = env.step(noise_7d)
                            frame = render_frame(env)
                            frame = add_text(
                                frame,
                                f"PERTURBATION  dpos={pos_delta*100} cm",
                                color=(255, 0, 0),
                                line=0,
                            )
                            frame = add_text(
                                frame,
                                f"drot={np.degrees(rot_delta)} deg",
                                color=(255, 0, 0),
                                line=1,
                            )
                            frames.append(frame)

                        # This is the state a trained policy would actually have to
                        # recover from -- it's what gets written into the dataset.
                        noisy_state = env.sim.get_state().flatten()
                        noisy_ee = np.hstack((obs_dict["robot0_eef_pos"], T.quat2axisangle(obs_dict["robot0_eef_quat"])))
                        noisy_gripper_qpos = obs_dict["robot0_gripper_qpos"].copy()
                        noisy_joint_pos = obs_dict["robot0_joint_pos"].copy()
                        noisy_quat = obs_dict["robot0_eef_quat"].copy()
                        agentview_img = np.flip(obs_dict["agentview_image"], axis=(0, 1))
                        eye_in_hand_img = np.flip(obs_dict["agentview_image"], axis=(0, 1))

                        # ---- PHASE 2: CLOSED-LOOP RECOVERY (video only) -----------------
                        # Drives the EE back toward pre_perturb_pos/quat with a simple
                        # P-controller and stops as soon as it's actually close, instead
                        # of blindly running a fixed number of inverse-noise steps.
                        recovered = False
                        for r_step in range(RECOVERY_MAX_STEPS):
                            cur_pos = obs_dict["robot0_eef_pos"]
                            cur_quat = obs_dict["robot0_eef_quat"]
                            pos_err = pre_perturb_pos - cur_pos
                            rot_err = orientation_error(pre_perturb_quat, cur_quat)

                            dist_pos = float(np.linalg.norm(pos_err))
                            dist_rot = float(np.linalg.norm(rot_err))

                            if dist_pos < RECOVERY_POS_TOL and dist_rot < RECOVERY_ROT_TOL:
                                recovered = True
                                break

                            pos_action = np.clip(RECOVERY_GAIN_POS * pos_err, -1.0, 1.0)
                            rot_action = np.clip(RECOVERY_GAIN_ROT * rot_err, -1.0, 1.0)
                            recovery_action = np.concatenate([pos_action, rot_action, [orig_gripper]]).astype(np.float32)

                            obs_dict, reward, done, info = env.step(recovery_action)
                            frame = render_frame(env)
                            frame = add_text(
                                frame,
                                f"RECOVERING  dist={dist_pos*100:.1f}cm / {np.degrees(dist_rot):.1f}deg",
                                color=(0, 165, 255),
                            )
                            frames.append(frame)

                        marker_color = (0, 255, 0) if recovered else (0, 0, 255)
                        marker_text = "RETURNED TO INITIAL POSITION" if recovered else "RECOVERY TIMED OUT"
                        for _ in range(RECOVERY_HOLD_FRAMES):
                            frame = render_frame(env)
                            frame = add_text(frame, marker_text, color=marker_color)
                            frames.append(frame)

                        # Snap physics to the exact original state so the task replay
                        # below is bit-identical to what actually gets stitched into the
                        # dataset (the recovery segment above is for visualization only).
                        env.sim.set_state_from_flattened(orig_states[t])
                        env.sim.forward()

                        video_path = (
                            Path(output_dir)
                            / f"{task_name}_epoch_{epoch}_demo_{demo_key}_aug_{new_demo_idx}.mp4"
                        )

                        # ---- PHASE 3: resume the scripted task --------------------------
                        for step in range(t, len(orig_actions)):
                            env.step(orig_actions[step])
                            frame = add_text(render_frame(env), "PERFORMING TASK", color=(0, 200, 0))
                            frames.append(frame)

                        last_frame = frames[-1]
                        for _ in range(20):
                            frames.append(last_frame)

                        imageio.mimsave(video_path, frames, fps=20)

                        # ------------------------------------------------------------------
                        # STITCHING LOGIC
                        # ------------------------------------------------------------------
                        # The noisy state is paired with the action the demo ACTUALLY takes
                        # next (orig_actions[t]) -- i.e. "regardless of the noisy state you
                        # ended up in, here is the action that continues the task." This is
                        # what teaches recovery. Previously this was paired with the
                        # perturbation action itself, which taught the opposite.
                        recovery_action_label = orig_actions[t]

                        new_actions = [recovery_action_label]
                        new_states = [noisy_state, orig_states[t]]
                        for k in range(t, len(orig_actions)):
                            new_actions.append(orig_actions[k])
                            if k < len(orig_actions) - 1:
                                new_states.append(orig_states[k + 1])

                        new_rewards = np.concatenate([[0.0], orig_rewards[t:]])
                        new_dones = np.concatenate([[0], orig_dones[t:]])

                        # robot_states convention: [gripper_qpos, eef_pos, eef_quat]
                        noisy_robot_state = np.concatenate([
                            noisy_gripper_qpos,
                            noisy_ee[:3],
                            noisy_quat,
                        ])

                        new_robot_states = np.concatenate(
                            [np.expand_dims(noisy_robot_state, axis=0), orig_robot_states[t:]], axis=0
                        )

                        grp = data_grp.create_group(f'demo_{new_demo_idx}')
                        grp.create_dataset('states', data=np.array(new_states))
                        grp.create_dataset('actions', data=np.array(new_actions))
                        grp.create_dataset('rewards', data=np.array(new_rewards))
                        grp.create_dataset('dones', data=np.array(new_dones))
                        grp.create_dataset('robot_states', data=np.array(new_robot_states))

                        obs_grp = grp.create_group('obs')
                        orig_agentview_flipped = np.flip(orig_obs_grp['agentview_rgb'][t:], axis=(1, 2))
                        orig_eye_in_hand_flipped = np.flip(orig_obs_grp['eye_in_hand_rgb'][t:], axis=(1, 2))

                        obs_grp.create_dataset('agentview_rgb', data=np.concatenate([np.expand_dims(agentview_img, axis=0), orig_agentview_flipped], axis=0))
                        obs_grp.create_dataset('eye_in_hand_rgb', data=np.concatenate([np.expand_dims(eye_in_hand_img, axis=0), orig_eye_in_hand_flipped], axis=0))
                        obs_grp.create_dataset('gripper_states', data=np.concatenate([np.expand_dims(noisy_gripper_qpos, axis=0), orig_obs_grp['gripper_states'][t:]], axis=0))
                        obs_grp.create_dataset('joint_states', data=np.concatenate([np.expand_dims(noisy_joint_pos, axis=0), orig_obs_grp['joint_states'][t:]], axis=0))
                        obs_grp.create_dataset('ee_states', data=np.concatenate([np.expand_dims(noisy_ee, axis=0), orig_obs_grp['ee_states'][t:]], axis=0))
                        obs_grp.create_dataset('ee_pos', data=np.concatenate([np.expand_dims(noisy_ee[:3], axis=0), orig_obs_grp['ee_pos'][t:]], axis=0))
                        obs_grp.create_dataset('ee_ori', data=np.concatenate([np.expand_dims(noisy_ee[3:], axis=0), orig_obs_grp['ee_ori'][t:]], axis=0))

                        grp.attrs['num_samples'] = len(new_actions)
                        grp.attrs['curriculum_epoch'] = epoch
                        grp.attrs['pos_mag_m'] = pos_mag
                        grp.attrs['rot_mag_rad'] = rot_mag
                        grp.attrs['recovered_in_video'] = recovered
                        grp.attrs['sampling_strategy'] = "early to uniform"
                        grp.attrs['model_file'] = f_in[f'data/{demo_key}'].attrs.get('model_file', '')
                        grp.attrs['init_state'] = f_in[f'data/{demo_key}'].attrs.get('init_state', new_states[0])

                        new_demo_idx += 1
                        success_count += 1

        print(f"Task {task_name}: Generated {success_count} successful augmented trajectories out of {len(demo_keys) * num_augmentations}")
        return True
    except Exception as e:
        print(f"Error processing {task_file}: {e}")
        traceback.print_exc()
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser()
    default_base = str(Path(__file__).resolve().parent.parent)
    parser.add_argument("--target_dir", type=str, default=f"{default_base}/data/LIBERO-datasets/libero_goal")
    parser.add_argument("--output_dir", type=str, default=f"{default_base}/data/LIBERO-datasets-augmented/libero_goal")
    parser.add_argument("--num_augmentations", type=int, default=2)
    parser.add_argument("--test_single", action="store_true", help="Run only on a single file for testing")
    parser.add_argument("--epoch", type=int, default=0, help="Current curriculum epoch")
    parser.add_argument("--total-epochs", type=int, default=50, help="Total curriculum epochs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    hdf5_files = glob.glob(os.path.join(args.target_dir, "*.hdf5"))
    if args.test_single:
        hdf5_files = [f for f in hdf5_files if "put_the_wine_bottle_on_the_rack_demo" in f]

    print(f"Found {len(hdf5_files)} tasks to process.")
    if len(hdf5_files) > 1:
        pool_args = [(f, args.output_dir, args.num_augmentations, args.epoch, args.total_epochs) for f in hdf5_files]
        with mp.Pool(processes=min(mp.cpu_count(), len(hdf5_files))) as pool:
            pool.starmap(process_task, pool_args)
    else:
        for f in hdf5_files:
            process_task(f, args.output_dir, args.num_augmentations, args.epoch, args.total_epochs)


if __name__ == "__main__":
    main()
