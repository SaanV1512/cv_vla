"""
Validate augmented LIBERO HDF5 trajectories produced by
augmentation/generate_curriculum_dataset.py.

Contract being verified:
  saved[0]         = state/obs BEFORE perturbation action
  saved action[0]  = perturbation noise_7d
  saved[1..K]      = K closed-loop recovery steps
  saved[K+1..]     = continued original-action execution
                     from the physically-recovered simulator state

Expected saved length = 1 + K + (T_orig - sampled_t)
  where T_orig is the original demo length and K is the number of
  recovery steps actually executed (0 <= K <= 60).

All arrays must have the same length: states, actions, rewards, dones,
robot_states, obs/agentview_rgb, obs/eye_in_hand_rgb, obs/gripper_states,
obs/joint_states, obs/ee_states, obs/ee_pos, obs/ee_ori.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


def validate_augmented_hdf5(orig_path: str, aug_path: str, max_demos: int = 5) -> None:
    print("=" * 60)
    print("VALIDATING AUGMENTED DATASET")
    print(f"Original  : {orig_path}")
    print(f"Augmented : {aug_path}")
    print("=" * 60)

    if not Path(aug_path).exists():
        print(f"ERROR: Augmented file does not exist: {aug_path}")
        return

    OBS_KEYS = [
        "agentview_rgb",
        "eye_in_hand_rgb",
        "gripper_states",
        "joint_states",
        "ee_states",
        "ee_pos",
        "ee_ori",
    ]

    with h5py.File(orig_path, "r") as f_orig, h5py.File(aug_path, "r") as f_aug:
        orig_demos = sorted(f_orig["data"].keys())
        aug_demos  = sorted(f_aug["data"].keys())

        print(f"Original demo count : {len(orig_demos)}")
        print(f"Augmented demo count: {len(aug_demos)}")
        print()

        all_ok = True
        records = []

        for aug_key in aug_demos[:max_demos]:
            aug_grp  = f_aug[f"data/{aug_key}"]
            aug_attrs = dict(aug_grp.attrs)

            # ---- read metadata written by the generator -------------------
            sampled_t    = int(aug_attrs.get("sampled_timestep",        -1))
            t_grasp      = int(aug_attrs.get("first_grasp_timestep",    -1))
            T_orig       = int(aug_attrs.get("orig_trajectory_length",  -1))
            K            = int(aug_attrs.get("num_recovery_steps",      -1))

            missing_meta = sampled_t < 0 or t_grasp < 0 or T_orig < 0 or K < 0
            if missing_meta:
                print(f"[{aug_key}]  WARN: audit metadata missing in HDF5 attrs. "
                      "Re-generate with the fixed pipeline.")

            # ---- actual array lengths -------------------------------------
            aug_actions  = aug_grp["actions"][:]
            aug_states   = aug_grp["states"][:]
            T_aug        = len(aug_actions)

            lengths = {
                "states":       len(aug_states),
                "actions":      T_aug,
                "rewards":      len(aug_grp["rewards"]),
                "dones":        len(aug_grp["dones"]),
                "robot_states": len(aug_grp["robot_states"]),
            }
            for k in OBS_KEYS:
                lengths[f"obs/{k}"] = len(aug_grp[f"obs/{k}"])

            mismatches = [k for k, v in lengths.items() if v != T_aug]

            # ---- expected length (if metadata present) --------------------
            expected_len = None
            if not missing_meta:
                expected_len = 1 + K + (T_orig - sampled_t)

            # ---- pre-grasp invariant -------------------------------------
            pre_grasp_ok = (sampled_t < t_grasp) if not missing_meta else None

            # ---- gripper channel must be unmodified at step 0 ------------
            # Compare aug_actions[0][6] with orig_actions[sampled_t][6]
            gripper_ok = None
            if not missing_meta:
                # Find matching original demo (same index, assuming 1:1 order)
                orig_key = orig_demos[aug_demos.index(aug_key) % len(orig_demos)]
                orig_actions = f_orig[f"data/{orig_key}/actions"][:]
                if 0 <= sampled_t < len(orig_actions):
                    orig_gripper   = float(orig_actions[sampled_t, 6])
                    aug_gripper_at_0 = float(aug_actions[0, 6])
                    gripper_ok = np.isclose(orig_gripper, aug_gripper_at_0, atol=1e-5)

            # ---- checks ---------------------------------------------------
            ok = (
                len(mismatches) == 0
                and (pre_grasp_ok is True or pre_grasp_ok is None)
                and (expected_len is None or T_aug == expected_len)
                and (gripper_ok is True or gripper_ok is None)
            )

            if not ok:
                all_ok = False

            status = "OK" if ok else "FAIL"
            print(f"[{status}] {aug_key}")
            print(f"       sampled_t={sampled_t}  t_grasp={t_grasp}  "
                  f"K_recovery={K}  T_orig={T_orig}")
            print(f"       aug_length={T_aug}  expected={expected_len}  "
                  f"match={T_aug == expected_len if expected_len is not None else 'n/a'}")
            print(f"       pre_grasp_ok={pre_grasp_ok}  gripper_ok={gripper_ok}")
            if mismatches:
                print(f"       LENGTH MISMATCHES: {mismatches}")
            print()

            records.append({
                "demo": aug_key,
                "sampled_t": sampled_t,
                "t_grasp": t_grasp,
                "T_orig": T_orig,
                "K_recovery": K,
                "T_aug": T_aug,
                "expected_len": expected_len,
                "length_match": T_aug == expected_len if expected_len is not None else None,
                "pre_grasp_ok": pre_grasp_ok,
                "gripper_ok": gripper_ok,
                "length_mismatches": mismatches,
                "action_shape": list(aug_actions.shape),
                "state_shape": list(aug_states.shape),
            })

        print("=" * 60)
        print("OVERALL:", "ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
        print()
        print(json.dumps(records, indent=2, default=str))
        print("=" * 60)


if __name__ == "__main__":
    orig_file = "data/LIBERO-datasets/libero_goal/put_the_wine_bottle_on_the_rack_demo.hdf5"
    aug_file  = "data/LIBERO-datasets/libero_goal_augmented/put_the_wine_bottle_on_the_rack_demo.hdf5"
    validate_augmented_hdf5(orig_file, aug_file, max_demos=5)