"""Tests de lectura, división y muestreo de parches."""

from pathlib import Path

import numpy as np
import pytest
import torch

from dae_microscopy.config import DataConfig
from dae_microscopy.data import (
    GpuPatchSampler,
    extract_fixed_patches,
    load_clean_images,
    load_image,
    load_real_noisy_pairs,
    verify_dataset,
)
from tests.conftest import FAKE_CAPTURES, FAKE_FOVS, FAKE_SIZE, FAKE_TYPES


def test_load_image_is_normalized(fake_fmd_root: Path) -> None:
    image = load_image(fake_fmd_root / FAKE_TYPES[0] / "gt" / "1" / "avg50.png")
    assert image.dtype == np.float32
    assert image.shape == (FAKE_SIZE, FAKE_SIZE)
    assert 0.0 <= image.min() and image.max() <= 1.0


def test_verify_dataset_counts_everything(fake_fmd_root: Path) -> None:
    report = verify_dataset(fake_fmd_root, FAKE_TYPES, FAKE_FOVS)
    for info in report.values():
        assert info["clean_images"] == FAKE_FOVS
        assert info["raw_captures"] == FAKE_FOVS * FAKE_CAPTURES
        assert info["missing"] == []


def test_splits_do_not_share_fields_of_view(fake_fmd_root: Path) -> None:
    """La división por campo de visión impide fugas entre entrenamiento y prueba."""
    data = DataConfig(root=str(fake_fmd_root), image_types=FAKE_TYPES)
    train = load_clean_images(data.root, FAKE_TYPES, data.train_fovs)
    test = load_clean_images(data.root, FAKE_TYPES, [data.test_fov])
    val = load_clean_images(data.root, FAKE_TYPES, [data.val_fov])
    train_keys = set(zip(train.image_types, train.fovs, strict=True))
    test_keys = set(zip(test.image_types, test.fovs, strict=True))
    val_keys = set(zip(val.image_types, val.fovs, strict=True))
    assert not train_keys & test_keys
    assert not train_keys & val_keys
    assert not val_keys & test_keys
    assert len(train) == len(FAKE_TYPES) * (FAKE_FOVS - 2)


def test_real_noisy_pairs_are_aligned(fake_fmd_root: Path) -> None:
    noisy, clean = load_real_noisy_pairs(fake_fmd_root, FAKE_TYPES, fov=19, averaged=1,
                                         captures=2)
    assert noisy.images.shape == clean.shape == (len(FAKE_TYPES) * 2, FAKE_SIZE, FAKE_SIZE)


def test_patch_sampler_shape_range_and_reproducibility() -> None:
    images = np.random.default_rng(0).random((5, 64, 64), dtype=np.float32)
    sampler = GpuPatchSampler(images, patch_size=32, device=torch.device("cpu"))
    first = sampler.sample(8, torch.Generator().manual_seed(1))
    second = sampler.sample(8, torch.Generator().manual_seed(1))
    assert first.shape == (8, 1, 32, 32)
    assert 0.0 <= first.min() and first.max() <= 1.0
    assert torch.equal(first, second)


def test_patch_sampler_returns_real_crops() -> None:
    """Sin volteos ni rotaciones, cada parche debe existir tal cual en alguna imagen."""
    images = np.arange(2 * 16 * 16, dtype=np.float32).reshape(2, 16, 16)
    sampler = GpuPatchSampler(images, patch_size=4, device=torch.device("cpu"))
    patch = sampler.sample(1, torch.Generator().manual_seed(3))[0, 0].numpy()
    # Los valores son únicos: recuperamos el parche original deshaciendo la transformación.
    candidates = [np.rot90(patch, -k) for k in range(4)]
    candidates += [np.fliplr(c) for c in candidates]
    found = False
    for candidate in candidates:
        top_left = candidate[0, 0]
        img, rest = divmod(int(top_left), 256)
        r, c = divmod(rest, 16)
        if r + 4 <= 16 and c + 4 <= 16 and np.array_equal(images[img, r:r + 4, c:c + 4],
                                                         candidate):
            found = True
    assert found


def test_patch_larger_than_image_is_rejected() -> None:
    with pytest.raises(ValueError):
        GpuPatchSampler(np.zeros((1, 16, 16), np.float32), 32, torch.device("cpu"))


def test_fixed_patches_are_deterministic() -> None:
    images = np.random.default_rng(0).random((3, 64, 64), dtype=np.float32)
    a = extract_fixed_patches(images, 10, 16, seed=5)
    b = extract_fixed_patches(images, 10, 16, seed=5)
    assert np.array_equal(a, b)
