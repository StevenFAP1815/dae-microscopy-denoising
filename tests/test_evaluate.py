"""Tests de métricas y baselines sobre casos de resultado conocido."""

import math

import numpy as np
import pytest

from dae_microscopy import evaluate as ev
from dae_microscopy.config import NoiseCondition


def test_psnr_of_identical_images_is_infinite() -> None:
    image = np.random.default_rng(0).random((32, 32))
    assert math.isinf(ev.psnr(image, image))


def test_psnr_known_value() -> None:
    """MSE = 0.01 con rango 1 → PSNR = 10·log10(1/0.01) = 20 dB."""
    target = np.zeros((10, 10))
    pred = np.full((10, 10), 0.1)
    assert ev.psnr(pred, target) == pytest.approx(20.0)


def test_ssim_of_identical_images_is_one() -> None:
    image = np.random.default_rng(0).random((64, 64))
    assert ev.ssim(image, image) == pytest.approx(1.0)


def test_noisy_set_is_reproducible() -> None:
    images = np.random.default_rng(0).random((2, 16, 16)).astype(np.float32)
    condition = NoiseCondition("poisson", 20)
    assert np.array_equal(ev.make_noisy_set(images, condition, 1),
                          ev.make_noisy_set(images, condition, 1))


def test_baselines_improve_noisy_smooth_image() -> None:
    """En una imagen suave con ruido, ambos filtros deben mejorar el PSNR."""
    y, x = np.mgrid[0:128, 0:128] / 128
    clean = (0.5 + 0.4 * np.sin(4 * x) * np.cos(3 * y)).astype(np.float32)[None]
    noisy = ev.make_noisy_set(clean, NoiseCondition("gaussian", 0.1), seed=0)
    base = ev.psnr(noisy[0], clean[0])
    assert ev.psnr(ev.gaussian_filter_denoise(noisy, 1.5)[0], clean[0]) > base
    assert ev.psnr(ev.median_filter_denoise(noisy, 5)[0], clean[0]) > base


def test_tune_baseline_picks_best_parameter() -> None:
    y, x = np.mgrid[0:64, 0:64] / 64
    clean = (0.5 + 0.4 * np.sin(3 * x)).astype(np.float32)[None]
    noisy = ev.make_noisy_set(clean, NoiseCondition("gaussian", 0.2), seed=0)
    best, score = ev.tune_baseline(ev.gaussian_filter_denoise, [0.1, 2.0], noisy, clean)
    assert best == 2.0  # con ruido fuerte, suavizar más es mejor
    assert score > ev.psnr(noisy[0].clip(0, 1), clean[0])


def test_summarize_mean_and_std() -> None:
    import pandas as pd

    scores = pd.DataFrame({"method": ["a", "a"], "psnr": [10.0, 20.0], "ssim": [0.5, 0.7]})
    summary = ev.summarize(scores, ["method"]).iloc[0]
    assert summary["psnr_mean"] == 15.0
    assert summary["ssim_mean"] == pytest.approx(0.6)
