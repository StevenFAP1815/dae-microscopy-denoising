"""Tests del entrenamiento: prueba de cordura y ejecución corta de extremo a extremo."""

from pathlib import Path

import numpy as np
import torch

from dae_microscopy.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    NoiseCondition,
    TrainConfig,
)
from dae_microscopy.train import overfit_single_batch, train_model

CPU = torch.device("cpu")


def _tiny_config() -> ExperimentConfig:
    return ExperimentConfig(
        seed=0,
        data=DataConfig(patch_size=32),
        model=ModelConfig(base_channels=8, depth=2, latent_channels=8),
        train=TrainConfig(batch_size=8, steps=20, learning_rate=1e-3, eval_every=10,
                          checkpoint_every=10, val_patches=8, amp=True),
    )


def _smooth_images(n: int, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:size, 0:size] / size
    return np.stack([
        (0.5 + 0.4 * np.sin(rng.uniform(2, 6) * x) * np.cos(rng.uniform(2, 6) * y))
        for _ in range(n)
    ]).astype(np.float32)


def test_model_can_overfit_a_single_batch() -> None:
    """Si la red no memoriza un lote fijo, hay un error en modelo, pérdida o datos."""
    losses = overfit_single_batch(_tiny_config(), NoiseCondition("gaussian", 0.1),
                                  _smooth_images(4), CPU, steps=150, batch_size=4)
    assert losses[-1] < 0.1 * losses[0]


def test_short_training_writes_artifacts(tmp_path: Path) -> None:
    result = train_model(_tiny_config(), NoiseCondition("poisson", 20), _smooth_images(6),
                         _smooth_images(2), CPU, tmp_path / "run")
    for name in ("history.csv", "best.pt", "last.pt", "summary.json"):
        assert (result.run_dir / name).exists()
    assert list(result.history["step"]) == [10, 20]
    assert np.isfinite(result.history["val_loss"]).all()
    assert not result.model.training  # se devuelve en modo evaluación
