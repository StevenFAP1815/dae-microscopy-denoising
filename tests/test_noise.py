"""Tests de los modelos de ruido: estadística, rango y reproducibilidad."""

import pytest
import torch

from dae_microscopy.config import NoiseCondition
from dae_microscopy.noise import add_gaussian_noise, add_poisson_noise, apply_noise, make_generator

CPU = torch.device("cpu")


def test_gaussian_noise_has_expected_statistics() -> None:
    clean = torch.full((1, 1, 256, 256), 0.5)
    noisy = add_gaussian_noise(clean, 0.1, make_generator(0, CPU))
    residual = noisy - clean
    assert abs(residual.mean().item()) < 0.002          # media cero
    assert residual.std().item() == pytest.approx(0.1, rel=0.02)  # σ correcta


def test_poisson_noise_variance_matches_signal() -> None:
    """En Poisson la varianza (en fotones) es igual a la media: Var = λ."""
    peak = 20.0
    clean = torch.full((1, 1, 256, 256), 0.5)  # λ = 10 fotones
    noisy = add_poisson_noise(clean, peak, make_generator(0, CPU))
    photons = noisy * peak
    assert photons.mean().item() == pytest.approx(10.0, rel=0.02)
    assert photons.var().item() == pytest.approx(10.0, rel=0.05)


def test_poisson_noise_is_non_negative_and_quantized() -> None:
    clean = torch.rand(1, 1, 64, 64)
    noisy = add_poisson_noise(clean, 5.0, make_generator(0, CPU))
    assert noisy.min().item() >= 0.0
    photons = noisy * 5.0
    assert torch.allclose(photons, photons.round())  # conteos enteros de fotones


def test_less_photons_means_more_noise() -> None:
    clean = torch.full((1, 1, 128, 128), 0.5)
    low = add_poisson_noise(clean, 5.0, make_generator(0, CPU))
    high = add_poisson_noise(clean, 50.0, make_generator(0, CPU))
    assert (low - clean).std() > (high - clean).std()


@pytest.mark.parametrize("condition", [NoiseCondition("gaussian", 0.1),
                                       NoiseCondition("poisson", 20)])
def test_noise_is_reproducible_with_seed(condition: NoiseCondition) -> None:
    clean = torch.rand(2, 1, 32, 32)
    a = apply_noise(clean, condition, make_generator(7, CPU))
    b = apply_noise(clean, condition, make_generator(7, CPU))
    c = apply_noise(clean, condition, make_generator(8, CPU))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
