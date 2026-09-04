# LIBERO Curriculum Augmentation

This directory contains the curriculum-based augmentation pipeline used to generate noisy, recovery-aware trajectories from existing LIBERO demonstrations.

## 1. Augmentation pipeline

The augmentation flow is implemented in:

- `augmentation/generate_curriculum_dataset.py`
- `augmentation/utils.py`
- `curriculum/scheduler.py`
- `curriculum/distributions.py`

The pipeline does the following:

1. Loads an original HDF5 task demo.
2. Identifies the first actual grasp event via the existing `actions[:, 6]` gripper signal logic.
3. Samples a valid pre-grasp timestep from the existing curriculum distribution.
4. Replays the original trajectory up to that timestep.
5. Applies a structured 6D end-effector perturbation.
6. Runs a closed-loop recovery controller to drive the end-effector back toward the original target pose.
7. Re-stitches the remaining original trajectory starting from the correct next action, without duplicating training labels.
8. Writes the augmented trajectory to the same HDF5 schema used by the original dataset.

This is a code-only documentation pass. The actual augmentation run is intentionally not executed here.

## 2. Existing timestep-selection system

The repo already implements the correct pre-grasp logic:

- The first actual grasp is the first index `i >= 1` such that `gripper[i] != gripper[i - 1]`.
- Only the first such change matters; later gripper changes and placing events are ignored.
- `D(t)` is defined relative to that first grasp boundary.
- Valid timesteps are `0 ... first_grasp - 1`.
- The curriculum timestep distribution favors earlier timesteps early in training and flattens toward uniform later.

No redesign of this logic was made; the augmentation step reuses the existing scheduler behavior.

## 3. Noise formulation and units

The active augmentation path now uses independent translational and rotational noise, with distinct magnitudes and independent random directions:

- `pos_dir = random unit vector in R^3`
- `rot_dir = independent random unit vector in R^3`
- `pos_noise = pos_dir * pos_mag`
- `rot_noise = rot_dir * rot_mag`
- `noise_6d = concatenate([pos_noise, rot_noise])`

Units:

- position noise is in meters
- rotation noise is in radians
- the combined 6D vector is intentionally not normalized

The generated action is converted to a 7D action preserving the original gripper value:

- `[dx, dy, dz, d_rx, d_ry, d_rz, original_gripper]`

All gripper perturbation is deliberately excluded from the noise vector.

The shared utility is `build_position_rotation_perturbation()` in `augmentation/utils.py`.

## 4. Magnitude schedule

Noise magnitudes are driven by the existing curriculum progress and are split into independent position/rotation schedules.

Reference schedule ranges:

- position: approximately `0.015 -> 0.09` meters
- rotation: approximately `0.05 -> 0.35` radians

The code uses the already-defined curriculum scheduler/progress state rather than introducing a second progress system.

## 5. Perturbation behavior

The environment is perturbed by injecting a 7D action whose first six channels are the sampled 6D perturbation and whose last channel keeps the original gripper state.

The perturbation is applied as an actual simulation step, but the perturbation action itself is not treated as a training label. The perturbation is used to move the observed state away from the expert trajectory, and the subsequent original trajectory is stitched back in once the robot is recovered.

The active augmentation path uses the explicit 6D position/rotation noise formulation and a bounded closed-loop recovery controller instead of the earlier scalar-noise and inverse-noise logic.

## 6. Closed-loop recovery

Recovery is no longer blind inverse noise (`recovery_action = -noise`).

Instead, the pipeline:

1. Records the target end-effector position and quaternion before perturbation.
2. Repeatedly reads the current end-effector pose.
3. Computes position error and axis-angle orientation error.
4. Applies bounded proportional control for translation and rotation.
5. Preserves the gripper value.
6. Stops once both errors are inside tolerance or the maximum step budget is reached.

This controller is intentionally used for simulation/visualization only and is not inserted into the training labels.

The recovery helper is `closed_loop_recovery_action()` in `augmentation/utils.py`.

## 7. Recovery vs training labels

Perturbation and recovery steps are not treated as learning targets.

The generated HDF5 arrays keep the original expert trajectory semantics for training labels:

- states remain aligned to actions
- rewards and dones remain aligned to action steps
- robot states remain aligned with the action stream
- perturbation/recovery actions do not become labels
- only the transition after the perturbation continues with the correct original action stream

## 8. State/action stitching

Important constraint: after perturbing at timestep `t`, the supervised sequence must continue from the original demonstrated transition at `t`.

The verified LIBERO convention is:

- `states[t] -- actions[t] --> states[t + 1]`

So the correct first pair after perturbation is:

- noisy state -> `orig_actions[t]`
- then `orig_state[t + 1] -> orig_actions[t + 1]`
- then `orig_state[t + 2] -> orig_actions[t + 2]`

This preserves the original action at index `t` exactly once, without duping or skipping any action, while keeping `states`, `actions`, `rewards`, `dones`, and `robot_states` aligned.

## 9. HDF5 output

The output schema preserves the existing HDF5 structure.

Per generated demo, the pipeline maintains the same top-level groups and array names used by the original dataset, including:

- `data/<demo_name>/states`
- `data/<demo_name>/actions`
- `data/<demo_name>/rewards`
- `data/<demo_name>/dones`
- `data/<demo_name>/robot_states`
- `data/<demo_name>/obs/...`

No incompatible schema change was introduced. The updated logic focuses on array alignment and keeping the original data conventions intact.

## 10. Training integration

The training pipeline is defined in:

- `training/dataset_loader.py`
- `training/train_curriculum.py`
- `curriculum/config.py`
- `curriculum/scheduler.py`

The real LIBERO dataset convention is:

- `states[t] -- actions[t] --> states[t + 1]`
- `actions` are the demonstrated control targets from the expert trajectory
- `states` are the pre-action frames recorded by the dataset collector
- `robot_states` are the appended proprioceptive state used as model context
- `rewards` and `dones` remain aligned to each action step

For augmented trajectories, the intended supervised pair is:

- noisy state / observation
- next demonstrated action

not the temporary perturbation action and not the recovery-controller action.

The loader in `training/dataset_loader.py` enforces this rule by ensuring the HDF5 arrays are aligned and that each action is a full 7D LIBERO action `[dx, dy, dz, d_rx, d_ry, d_rz, gripper]`.

The first training sample after a perturbation contains:

- the noisy state (or observation assembled from state + robot_state)
- the original demonstrated action that immediately follows the perturbation point

This means the model learns the continuation action from the noisy observation, not the artificial perturbation or recovery action.

## 11. Files changed

- `augmentation/utils.py`
- `augmentation/generate_curriculum_dataset.py`
- `augmentation/preprocess_gripper_boundaries.py`
- `curriculum/config.py`
- `training/dataset_loader.py`
- `training/train_curriculum.py`
- `configs/easy.yaml`
- `configs/medium.yaml`
- `configs/hard.yaml`
- `README.md`

## 12. Exact future augmentation command syntax

The following command syntax is the expected pattern for a future augmentation run. This is documentation only and should not be executed yet.

`DO NOT RUN YET — DOCUMENTATION ONLY`

```bash
python cv_vla/augmentation/generate_curriculum_dataset.py \
  --target_dir cv_vla/data/LIBERO-datasets/libero_goal \
  --output_dir cv_vla/data/LIBERO-datasets-augmented/libero_goal \
  --epoch 0 \
  --total-epochs 50 \
  --num_augmentations 2
```

For a single-file smoke test (also documentation only):

```bash
python cv_vla/augmentation/generate_curriculum_dataset.py \
  --target_dir cv_vla/data/LIBERO-datasets/libero_goal \
  --output_dir cv_vla/data/LIBERO-datasets-augmented/libero_goal \
  --test_single \
  --epoch 0 \
  --total-epochs 50
```

## 13. Actual training entry point

There is no complete runnable training CLI in this repository. The actual training API is the function `train_with_curriculum()` in `training/train_curriculum.py`, but it requires a caller-defined model, optimizer, and loss function.

`DO NOT RUN YET — DOCUMENTATION ONLY`

```bash
python - <<'PY'
from cv_vla.training.train_curriculum import train_with_curriculum
from cv_vla.curriculum.config import CurriculumConfig

# model = ...
# optimizer = ...
# loss_fn = ...

config = CurriculumConfig(
    total_epochs=50,
    schedule="linear",
    num_augmentations=2,
    random_seed=0,
    enable_curriculum=True,
    dataset_dir="cv_vla/data/LIBERO-datasets-augmented/libero_goal",
    checkpoint_dir="cv_vla/checkpoints",
    batch_size=32,
    learning_rate=1e-4,
)

# history = train_with_curriculum(model, optimizer, loss_fn, config=config)
PY
```

This is the repository’s actual integration contract; it is not a complete standalone command because the model/optimizer/loss_fn are defined outside this repo.

## 14. Notes and issues found in the existing timestep system

The repo's existing first-grasp and D(t) logic was already correct and remained in place. The specific bug that needed fixing was the augmentation path itself: it was reusing stale scalar-noise logic and blind inverse-noise recovery, and it was stitching actions in a way that could duplicate or skip the next original action.

The updated implementation keeps the valid pre-grasp timestep system intact while fixing the augmentation/recovery stitching problem without modifying the underlying first-change semantics.
