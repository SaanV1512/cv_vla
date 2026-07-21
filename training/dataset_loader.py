"""PyTorch dataset wrapper for curriculum-augmented HDF5 trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class CurriculumDataset(Dataset):
    """Load curriculum-augmented demonstrations from HDF5 files."""

    def __init__(self, dataset_path: Optional[Union[str, Path]] = None, dataset_dir: Optional[Union[str, Path]] = None):
        self.dataset_files = self._resolve_dataset_files(dataset_path=dataset_path, dataset_dir=dataset_dir)
        self.samples: List[Tuple[str, str, int]] = []
        self._file_handles: Dict[str, h5py.File] = {}

        for file_path in self.dataset_files:
            with h5py.File(file_path, "r") as handle:
                data_group = handle.get("data")
                if data_group is None:
                    continue
                for demo_name in data_group.keys():
                    demo_group = data_group[demo_name]
                    if "states" not in demo_group or "actions" not in demo_group:
                        continue
                    states = demo_group["states"]
                    actions = demo_group["actions"]
                    sample_count = min(len(states), len(actions))
                    for sample_idx in range(sample_count):
                        self.samples.append((str(file_path), demo_name, sample_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        file_path, demo_name, sample_idx = self.samples[idx]
        demo_group = self._get_demo_group(file_path, demo_name)

        state = np.asarray(demo_group["states"][sample_idx], dtype=np.float32).reshape(-1)
        action = np.asarray(demo_group["actions"][sample_idx], dtype=np.float32).reshape(-1)

        if "robot_states" in demo_group:
            robot_state = np.asarray(demo_group["robot_states"][sample_idx], dtype=np.float32).reshape(-1)
            observation = np.concatenate([state, robot_state])
        else:
            observation = state

        curriculum_metadata = self._read_curriculum_metadata(demo_group)

        return {
            "states": torch.tensor(state, dtype=torch.float32),
            "actions": torch.tensor(action, dtype=torch.float32),
            "observations": torch.tensor(observation, dtype=torch.float32),
            "curriculum_epoch": torch.tensor(curriculum_metadata["curriculum_epoch"], dtype=torch.long),
            "avg_mag": torch.tensor(curriculum_metadata["avg_mag"], dtype=torch.float32),
            "observation": torch.tensor(observation, dtype=torch.float32),
            "action": torch.tensor(action, dtype=torch.float32),
        }

    def _get_demo_group(self, file_path: str, demo_name: str):
        handle = self._get_handle(file_path)
        return handle["data"][demo_name]

    @staticmethod
    def _read_curriculum_metadata(demo_group: h5py.Group) -> Dict[str, float]:
        """Read curriculum metadata from a demo group with sensible defaults."""
        return {
            "curriculum_epoch": int(demo_group.attrs.get("curriculum_epoch", 0)),
            "avg_mag": float(demo_group.attrs.get("avg_mag", 0.0)),
        }

    def _get_handle(self, file_path: str) -> h5py.File:
        if file_path not in self._file_handles:
            self._file_handles[file_path] = h5py.File(file_path, "r")
        return self._file_handles[file_path]

    def close(self) -> None:
        for handle in self._file_handles.values():
            handle.close()
        self._file_handles.clear()

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _resolve_dataset_files(dataset_path: Optional[Union[str, Path]] = None, dataset_dir: Optional[Union[str, Path]] = None) -> List[str]:
        if dataset_path is not None:
            path = Path(dataset_path)
            if path.is_file():
                return [str(path)]
            if path.is_dir():
                return [str(candidate) for candidate in sorted(path.glob("*.hdf5"))]
            return []

        if dataset_dir is None:
            return []

        directory = Path(dataset_dir)
        if not directory.exists():
            return []
        return [str(candidate) for candidate in sorted(directory.glob("*.hdf5"))]
