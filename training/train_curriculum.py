"""Curriculum-based training wrapper for augmented datasets and LeRobot-style supervision."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import torch
from torch.utils.data import DataLoader

from cv_vla.augmentation.utils import set_reproducible_seed
from cv_vla.curriculum.config import CurriculumConfig
from cv_vla.curriculum.scheduler import CurriculumScheduler
from cv_vla.training.dataset_loader import CurriculumDataset


def load_curriculum_config(config_path: Optional[Union[str, Path]] = None) -> CurriculumConfig:
    """Load a curriculum configuration from a YAML file or return defaults."""
    if config_path is None:
        return CurriculumConfig()
    return CurriculumConfig.from_yaml(config_path)


def build_scheduler(config: CurriculumConfig) -> CurriculumScheduler:
    """Create a scheduler from the curriculum configuration."""
    return CurriculumScheduler(
        total_epochs=config.total_epochs,
        initial_mag=config.initial_mag,
        final_mag=config.final_mag,
        schedule=config.schedule,
    )


def _default_train_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    data_loader: DataLoader,
    device: torch.device,
) -> float:
    """Run a simple supervised training epoch over the provided batches."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in data_loader:
        observations = batch["observation"].to(device)
        actions = batch["action"].to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(observations)
        loss = criterion(predictions, actions)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * observations.size(0)
        total_samples += observations.size(0)

    return total_loss / max(total_samples, 1)


def train_with_curriculum(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    config: Optional[Union[CurriculumConfig, Dict[str, Any]]] = None,
    config_path: Optional[Union[str, Path]] = None,
    dataset_path: Optional[Union[str, Path]] = None,
    dataset_dir: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    train_fn: Optional[Callable[..., float]] = None,
    verbose: bool = True,
) -> list[Dict[str, Any]]:
    """Orchestrate curriculum-based training with optional dataset loading."""
    if isinstance(config, dict):
        config = CurriculumConfig.from_dict(config)
    elif config is None:
        config = load_curriculum_config(config_path)

    if not isinstance(config, CurriculumConfig):
        raise TypeError("config must be a CurriculumConfig or dictionary")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_reproducible_seed(config.random_seed)
    scheduler = build_scheduler(config)
    checkpoint_path = Path(checkpoint_dir or config.checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    dataset = CurriculumDataset(dataset_path=dataset_path or config.dataset_path, dataset_dir=dataset_dir or config.dataset_dir)
    data_loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)

    history: list[Dict[str, Any]] = []
    for epoch in range(config.total_epochs):
        curriculum_state = scheduler.get_curriculum_state(epoch)
        avg_mag = float(curriculum_state["avg_mag"])
        progress = float(curriculum_state["progress"])

        if config.enable_curriculum:
            timestep = scheduler.sample_timestep(epoch, config.t_min, config.t_max)
        else:
            timestep = None

        if train_fn is None:
            loss = _default_train_epoch(model, optimizer, criterion, data_loader, device)
        else:
            loss = float(train_fn(model, optimizer, criterion, data_loader, device, curriculum_state))

        learning_rate = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "progress": progress,
            "avg_mag": avg_mag,
            "loss": loss,
            "learning_rate": learning_rate,
            "timestep": timestep,
        }
        history.append(record)

        if verbose:
            print(
                f"epoch={epoch} progress={progress:.3f} avg_mag={avg_mag:.4f} "
                f"loss={loss:.6f} lr={learning_rate:.6e}"
            )

        checkpoint_file = checkpoint_path / f"checkpoint_epoch_{epoch}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config.to_dict(),
                "curriculum_state": curriculum_state,
                "loss": loss,
            },
            checkpoint_file,
        )

    dataset.close()
    return history
