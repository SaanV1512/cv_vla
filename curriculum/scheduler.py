"""
Curriculum Scheduler

Controls:
1. Perturbation magnitude
2. Probability of sampling perturbation timestep

Everything else in the pipeline should query this scheduler.
"""

import numpy as np


class CurriculumScheduler:
    def __init__(
        self,
        total_epochs: int,
        initial_mag: float = 0.1,
        final_mag: float = 0.678342,
        schedule: str = "linear",
    ):
        self.total_epochs = total_epochs
        self.initial_mag = initial_mag
        self.final_mag = final_mag
        self.schedule = schedule

    def progress(self, epoch: int):
        """Return normalized training progress in [0,1]."""
        return min(max(epoch / self.total_epochs, 0.0), 1.0)

    # Magnitude Curriculum

    def get_avg_mag(self, epoch: int):

        p = self.progress(epoch)

        if self.schedule == "linear":
            return self.initial_mag + p * (
                self.final_mag - self.initial_mag
            )

        elif self.schedule == "cosine":
            weight = 0.5 * (1 - np.cos(np.pi * p))
            return self.initial_mag + weight * (
                self.final_mag - self.initial_mag
            )

        else:
            raise ValueError("Unknown schedule")

    # Probability Curriculum

    def sample_timestep(
        self,
        epoch: int,
        t_min: int,
        t_max: int,
    ):
        """
        Sample timestep according to a curriculum.

        Early epochs:
            mostly early timesteps

        Later epochs:
            almost uniform
        """

        timesteps = np.arange(t_min, t_max + 1)

        p = self.progress(epoch)

        n = len(timesteps)

        # linearly decreasing weights
        x = np.linspace(0, 1, n)
        early_bias = np.exp(-5 * x)  # exponential decay
        # uniform weights
        uniform = np.ones(n)

        # interpolate
        weights = (1 - p) * early_bias + p * uniform

        weights = weights / weights.sum()

        return np.random.choice(
            timesteps,
            p=weights,
        )

    #########################################################

    def get_curriculum_state(self, epoch):

        return {
            "epoch": epoch,
            "progress": self.progress(epoch),
            "avg_mag": self.get_avg_mag(epoch),
        }