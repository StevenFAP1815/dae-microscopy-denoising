"""Tests de la carga y validación de la configuración."""

from pathlib import Path

import pytest
import torch

from dae_microscopy.config import DataConfig, NoiseCondition, load_config, set_seed

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_config_loads() -> None:
    config = load_config(DEFAULT_CONFIG)
    assert len(config.data.image_types) == 12
    assert len(config.noise_conditions) == 6


def test_splits_are_disjoint() -> None:
    """Prueba, validación y entrenamiento no comparten campos de visión (sin fugas)."""
    data = load_config(DEFAULT_CONFIG).data
    assert data.test_fov not in data.train_fovs
    assert data.val_fov not in data.train_fovs
    assert len(data.train_fovs) == data.num_fovs - 2


def test_same_val_and_test_fov_is_rejected() -> None:
    with pytest.raises(ValueError):
        DataConfig(test_fov=19, val_fov=19)


@pytest.mark.parametrize("kind, level", [("salt", 0.1), ("gaussian", 0.0), ("poisson", -5)])
def test_invalid_noise_condition_is_rejected(kind: str, level: float) -> None:
    with pytest.raises(ValueError):
        NoiseCondition(kind, level)


def test_noise_condition_name() -> None:
    assert NoiseCondition("gaussian", 0.1).name == "gaussian_0.1"
    assert NoiseCondition("poisson", 20).name == "poisson_20"


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("train:\n  learnign_rate: 0.1\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_config(bad_config)


def test_set_seed_makes_torch_reproducible() -> None:
    set_seed(123)
    first = torch.rand(3)
    set_seed(123)
    second = torch.rand(3)
    assert torch.equal(first, second)
