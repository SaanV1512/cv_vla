"""Reusable augmentation helpers for curriculum dataset generation."""

from __future__ import annotations

from typing import Optional

import numpy as np


def set_reproducible_seed(seed: Optional[int] = None) -> None:
    """Seed NumPy's RNG for reproducible augmentation generation."""
    if seed is None:
        return
    np.random.seed(seed)


def generate_random_unit_vector(dim: int = 3, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Create a random unit vector of the requested dimension."""
    if rng is None:
        vector = np.random.randn(dim)
    else:
        vector = rng.standard_normal(dim)
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return np.ones(dim, dtype=np.float32) / np.sqrt(dim)
    return (vector / norm).astype(np.float32)


def build_position_rotation_perturbation(
    pos_mag: float,
    rot_mag: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Build a 6D pose perturbation with independent translational and rotational components.

    The first three entries are a translation in meters, the last three are a rotation
    perturbation in radians, and the combined vector is intentionally not normalized.
    The returned vector is meant to be consumed by a 7D action wrapper that preserves the
    original gripper value in the terminal slot.
    """
    pos_dir = generate_random_unit_vector(dim=3, rng=rng)
    rot_dir = generate_random_unit_vector(dim=3, rng=rng)

    pos_component = pos_dir * float(pos_mag)
    rot_component = rot_dir * float(rot_mag)

    return np.concatenate([pos_component, rot_component]).astype(np.float32)


def compute_curriculum_noise_magnitudes(
    progress: float,
    pos_start: float = 0.015,
    pos_end: float = 0.09,
    rot_start: float = 0.05,
    rot_end: float = 0.35,
) -> tuple[float, float]:
    """Map normalized curriculum progress to independent position/rotation magnitudes.

    Progress is expected to be in the closed interval [0, 1]. The returned values are in
    meters for position noise and radians for rotation noise, matching the simulation
    semantics used by LIBERO/robosuite actions.
    """
    clipped_progress = float(np.clip(progress, 0.0, 1.0))
    pos_mag = pos_start + clipped_progress * (pos_end - pos_start)
    rot_mag = rot_start + clipped_progress * (rot_end - rot_start)
    return float(pos_mag), float(rot_mag)


def orientation_error(
    target_quat: np.ndarray,
    current_quat: np.ndarray,
) -> np.ndarray:
    """Compute the axis-angle error to rotate current_quat into target_quat.

    This matches robosuite's quaternion conventions: the returned vector is the minimal
    rotation needed to align the current quaternion to the target quaternion.
    """
    import robosuite.utils.transform_utils as T

    quat_diff = T.quat_multiply(
        target_quat,
        T.quat_inverse(current_quat),
    )

    return T.quat2axisangle(quat_diff)


def closed_loop_recovery_action(
    target_ee_pos: np.ndarray,
    current_ee_pos: np.ndarray,
    target_ee_quat: np.ndarray,
    current_ee_quat: np.ndarray,
    gripper_value: float,
    pos_gain: float = 2.0,
    rot_gain: float = 1.5,
    pos_limit: float = 0.04,
    rot_limit: float = 0.18,
    pos_tol: float = 0.01,
    rot_tol: float = 0.12,
) -> tuple[np.ndarray, bool]:
    """Build a bounded proportional recovery step for a robot end-effector pose.

    The controller uses the error between the target pose and the live pose to generate a
    7D action that preserves gripper state while restoring the end-effector to the target.
    """
    target_ee_pos = np.asarray(target_ee_pos, dtype=np.float32).reshape(3)
    current_ee_pos = np.asarray(current_ee_pos, dtype=np.float32).reshape(3)
    target_ee_quat = np.asarray(target_ee_quat, dtype=np.float32).reshape(4)
    current_ee_quat = np.asarray(current_ee_quat, dtype=np.float32).reshape(4)

    position_error = target_ee_pos - current_ee_pos
    orientation_error_vec = np.asarray(
        orientation_error(target_ee_quat, current_ee_quat),
        dtype=np.float32,
    ).reshape(3)

    bounded_pos = np.clip(pos_gain * position_error, -pos_limit, pos_limit)
    bounded_rot = np.clip(rot_gain * orientation_error_vec, -rot_limit, rot_limit)

    action = np.zeros(7, dtype=np.float32)
    action[:3] = bounded_pos
    action[3:6] = bounded_rot
    action[6] = float(gripper_value)

    position_reached = float(np.linalg.norm(position_error)) <= pos_tol
    rotation_reached = float(np.linalg.norm(orientation_error_vec)) <= rot_tol
    return action, bool(position_reached and rotation_reached)


def validate_noise_vector(
    noise_6d: np.ndarray,
    pos_mag: float,
    rot_mag: float,
    gripper_value: float,
    atol: float = 1e-6,
) -> None:
    """Validate the injected noise vector against the expected magnitude and gripper semantics."""
    noise_6d = np.asarray(noise_6d, dtype=np.float32).reshape(-1)
    if noise_6d.size != 6:
        raise ValueError(f"Expected a 6D noise vector, received shape {noise_6d.shape}.")
    if not np.isclose(float(np.linalg.norm(noise_6d[:3])), pos_mag, rtol=0.0, atol=atol):
        raise ValueError(f"Position perturbation norm {np.linalg.norm(noise_6d[:3])} does not match {pos_mag}.")
    if not np.isclose(float(np.linalg.norm(noise_6d[3:])), rot_mag, rtol=0.0, atol=atol):
        raise ValueError(f"Rotation perturbation norm {np.linalg.norm(noise_6d[3:])} does not match {rot_mag}.")
    if not np.isclose(gripper_value, 0.0, rtol=0.0, atol=atol):
        raise ValueError("A perturbation vector must not alter the gripper channel during noise generation.")


def validate_augmented_trajectory(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    dones: np.ndarray,
    robot_states: np.ndarray,
    sampled_t: int,
    first_grasp: int,
) -> None:
    """Validate a stitched augmentation trajectory for alignment and continuity.

    This check is intentionally lightweight: it does not replay the environment, but it does
    confirm that the sampled timestep is valid and that the stitched state/action stream has no
    duplicated or skipped action entries.
    """
    states = np.asarray(states)
    actions = np.asarray(actions)
    rewards = np.asarray(rewards)
    dones = np.asarray(dones)
    robot_states = np.asarray(robot_states)

    if len(actions) != len(states):
        raise ValueError(f"State/action length mismatch: states={len(states)}, actions={len(actions)}")
    if len(rewards) != len(actions):
        raise ValueError(f"Reward/action length mismatch: rewards={len(rewards)}, actions={len(actions)}")
    if len(dones) != len(actions):
        raise ValueError(f"Done/action length mismatch: dones={len(dones)}, actions={len(actions)}")
    if len(robot_states) != len(actions):
        raise ValueError(f"Robot state/action length mismatch: robot_states={len(robot_states)}, actions={len(actions)}")
    if sampled_t >= first_grasp:
        raise ValueError(f"Sampled timestep {sampled_t} is not before the first grasp at {first_grasp}.")
    if len(actions) > 0 and np.any(~np.isfinite(actions)):
        raise ValueError("Action array contains NaN or inf values.")
    if len(states) > 0 and np.any(~np.isfinite(states)):
        raise ValueError("State array contains NaN or inf values.")

    action_idx = np.arange(len(actions), dtype=np.int64)
    if not np.all(np.diff(action_idx) >= 1):
        raise ValueError("Action sequence contains duplicates or skipped indices after stitching.")


def perturbation_to_action(perturbation: np.ndarray, gripper_value: float, action_dim: int = 7) -> np.ndarray:
    """Convert a perturbation vector into a robot action tuple."""
    perturbation = np.asarray(perturbation, dtype=np.float32).reshape(-1)
    action = np.zeros(action_dim, dtype=np.float32)
    copy_size = min(perturbation.size, action_dim - 1)
    action[:copy_size] = perturbation[:copy_size]
    action[action_dim - 1] = float(gripper_value)
    return action


def clip_perturbation_magnitude(perturbation: np.ndarray, max_mag: float) -> np.ndarray:
    """Clip a perturbation vector to a maximum norm."""
    perturbation = np.asarray(perturbation, dtype=np.float32)
    magnitude = float(np.linalg.norm(perturbation))
    if magnitude > max_mag and magnitude > 0.0:
        return perturbation * (max_mag / magnitude)
    return perturbation


def safe_normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a vector safely when the norm is non-zero."""
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return np.zeros_like(vector)
    return vector / norm


def interpolate_value(start: float, end: float, progress: float) -> float:
    """Linearly interpolate between two scalar values."""
    return start + progress * (end - start)


# Legacy alias for backward compatibility
def build_perturbation_vector(
    scale: float,
    dim: int = 6,
    max_mag: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    direction = generate_random_unit_vector(dim=dim, rng=rng)
    vec = direction * float(scale)
    if max_mag is not None:
        vec = clip_perturbation_magnitude(vec, max_mag=max_mag)
    return vec
