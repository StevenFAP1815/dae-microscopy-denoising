"""Tests de la arquitectura del DAE."""

import pytest
import torch

from dae_microscopy.model import ConvDAE, count_parameters


@pytest.mark.parametrize("size", [64, 128, 512])
def test_output_shape_matches_input(size: int) -> None:
    """Totalmente convolucional: entrena con parches y procesa imágenes completas."""
    model = ConvDAE(base_channels=8, depth=3, latent_channels=8).eval()
    x = torch.rand(2, 1, size, size)
    with torch.no_grad():
        assert model(x).shape == x.shape


def test_latent_is_a_bottleneck() -> None:
    model = ConvDAE(base_channels=32, depth=3, latent_channels=32)
    x = torch.rand(1, 1, 128, 128)
    z = model.encode(x)
    assert z.shape == (1, 32, 16, 16)
    assert z.numel() < x.numel()  # el código latente es más pequeño que la entrada
    assert model.compression_ratio() == pytest.approx(0.5)


def test_rejects_sizes_not_divisible_by_downsampling_factor() -> None:
    model = ConvDAE(base_channels=8, depth=3, latent_channels=8)
    with pytest.raises(ValueError):
        model(torch.rand(1, 1, 100, 100))


def test_default_model_size_is_reasonable() -> None:
    """Modelo pequeño: entrena rápido y no tiene capacidad para memorizar el dataset."""
    params = count_parameters(ConvDAE())
    assert 1e5 < params < 1e7


def test_gradients_reach_all_layers() -> None:
    """Si algún parámetro no recibe gradiente, hay una rama desconectada."""
    model = ConvDAE(base_channels=8, depth=2, latent_channels=4)
    loss = model(torch.rand(2, 1, 32, 32)).pow(2).mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
