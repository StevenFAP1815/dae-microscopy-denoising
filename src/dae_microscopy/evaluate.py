"""Métricas, métodos clásicos de referencia (baselines) y evaluación.

Métricas:
* PSNR (relación señal/ruido de pico, en dB): 10·log10(MAX²/MSE). Mide el
  error por píxel en escala logarítmica; +3 dB equivale a reducir el MSE a la mitad.
* SSIM (índice de similitud estructural, entre -1 y 1): compara luminancia,
  contraste y estructura en ventanas locales, más cercano a la percepción.

Ninguna de las dos garantiza que se conserve la información biológica; por
eso se complementan con un análisis cualitativo y con mapas de error.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from skimage.metrics import structural_similarity

from dae_microscopy.config import NoiseCondition
from dae_microscopy.noise import apply_noise, make_generator

DATA_RANGE = 1.0  # las imágenes están normalizadas a [0, 1]

# Rejillas de hiperparámetros de los baselines. Se ajustan en validación para
# que la comparación con el DAE sea justa: cada método usa su mejor versión.
GAUSSIAN_SIGMAS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MEDIAN_SIZES = (3, 5, 7, 9)


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = DATA_RANGE) -> float:
    """PSNR en dB entre dos imágenes."""
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(data_range**2 / mse)


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = DATA_RANGE) -> float:
    """SSIM con la implementación de referencia de scikit-image (ventana 7x7)."""
    return float(structural_similarity(pred, target, data_range=data_range))


# --------------------------------------------------------------------------- #
# Generación de conjuntos ruidosos de prueba
# --------------------------------------------------------------------------- #
def make_noisy_set(images: np.ndarray, condition: NoiseCondition, seed: int) -> np.ndarray:
    """Añade ruido con semilla fija a un conjunto de imágenes (en CPU, reproducible).

    La semilla fija garantiza que todos los métodos se evalúan exactamente
    sobre las mismas imágenes ruidosas.
    """
    generator = make_generator(seed, torch.device("cpu"))
    noisy = apply_noise(torch.from_numpy(images), condition, generator)
    return noisy.numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# Métodos de eliminación de ruido
# --------------------------------------------------------------------------- #
@torch.no_grad()
def denoise_with_model(
    model: torch.nn.Module, noisy: np.ndarray, device: torch.device, batch_size: int = 8
) -> np.ndarray:
    """Aplica el DAE a imágenes completas (N, H, W).

    La red es totalmente convolucional, así que procesa imágenes de 512x512
    aunque se haya entrenado con parches de 128x128.
    """
    model.eval()
    outputs = []
    for start in range(0, len(noisy), batch_size):
        batch = torch.from_numpy(noisy[start : start + batch_size]).unsqueeze(1).to(device)
        outputs.append(model(batch).float().clamp(0, 1).squeeze(1).cpu().numpy())
    return np.concatenate(outputs)


def gaussian_filter_denoise(noisy: np.ndarray, sigma: float) -> np.ndarray:
    """Filtro gaussiano: promedio ponderado de vecinos. Reduce ruido pero desenfoca bordes."""
    return np.stack([ndimage.gaussian_filter(img, sigma) for img in noisy]).clip(0, 1)


def median_filter_denoise(noisy: np.ndarray, size: int) -> np.ndarray:
    """Filtro de mediana: robusto a valores extremos y conserva mejor los bordes."""
    return np.stack([ndimage.median_filter(img, size=size) for img in noisy]).clip(0, 1)


def tune_baseline(
    method: Callable[[np.ndarray, float], np.ndarray],
    params: Iterable[float],
    noisy_val: np.ndarray,
    clean_val: np.ndarray,
) -> tuple[float, float]:
    """Elige el parámetro del baseline que maximiza el PSNR medio en validación.

    Returns:
        (mejor parámetro, PSNR medio obtenido con él).
    """
    best_param, best_score = None, -np.inf
    for param in params:
        restored = method(noisy_val, param)
        score = float(np.mean([psnr(r, c) for r, c in zip(restored, clean_val, strict=True)]))
        if score > best_score:
            best_param, best_score = param, score
    return best_param, best_score


# --------------------------------------------------------------------------- #
# Evaluación
# --------------------------------------------------------------------------- #
def score_images(
    restored: np.ndarray,
    clean: np.ndarray,
    image_types: list[str],
    **labels: str | float,
) -> pd.DataFrame:
    """PSNR y SSIM por imagen, con etiquetas que identifican el experimento.

    Guardar el resultado por imagen (y no solo la media) permite calcular la
    desviación estándar y analizar por tipo de microscopio sin repetir nada.
    """
    rows = []
    for i, (r, c) in enumerate(zip(restored, clean, strict=True)):
        rows.append(
            {**labels, "image_index": i, "image_type": image_types[i],
             "psnr": psnr(r, c), "ssim": ssim(r, c)}
        )
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    """Media y desviación estándar de PSNR y SSIM por grupo."""
    summary = scores.groupby(group_by, sort=False)[["psnr", "ssim"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    device: torch.device,
    image_size: int = 512,
    repeats: int = 20,
    warmup: int = 5,
) -> dict[str, float]:
    """Latencia de inferencia de una imagen (ms) en el dispositivo dado.

    Se descartan las primeras ejecuciones (calentamiento): incluyen la
    selección de algoritmos de cuDNN y la reserva de memoria, que no
    representan el uso normal. En GPU se sincroniza antes de medir porque
    las operaciones de CUDA son asíncronas.
    """
    model.eval()
    x = torch.rand(1, 1, image_size, image_size, device=device)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return {
        "device": str(device),
        "image_size": image_size,
        "latency_ms_mean": float(np.mean(times)),
        "latency_ms_std": float(np.std(times)),
    }
