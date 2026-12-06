"""Modelos de ruido de adquisición en microscopía de fluorescencia.

Dos fuentes físicas dominan el ruido de un detector de fluorescencia:

* Ruido de disparo (Poisson): los fotones llegan de forma aleatoria. Si se
  esperan λ fotones en un píxel, el conteo observado sigue una Poisson(λ), cuya
  varianza es igual a λ. Por eso el ruido depende de la señal y su peso
  relativo (1/√λ) crece cuando hay poca luz.
* Ruido de lectura (gaussiano): lo añade la electrónica del sensor, con
  media cero y varianza constante, independiente de la señal.

Las funciones trabajan con tensores de PyTorch para generar el ruido
directamente en la GPU, lote a lote (ver docs/decisions.md, D3).
"""

from __future__ import annotations

import torch

from dae_microscopy.config import NoiseCondition


def add_gaussian_noise(
    clean: torch.Tensor, sigma: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Añade ruido gaussiano aditivo N(0, σ²) a imágenes en [0, 1].

    No se recorta el resultado a [0, 1]. Recortar sesgaría el ruido, que dejaría
    de tener media cero en los píxeles oscuros, y mezclaría dos efectos
    (ruido y saturación) que conviene estudiar por separado.
    """
    noise = torch.randn(
        clean.shape, generator=generator, device=clean.device, dtype=clean.dtype
    )
    return clean + sigma * noise


def add_poisson_noise(
    clean: torch.Tensor, peak: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Simula ruido de disparo de Poisson.

    La intensidad normalizada se convierte en un número esperado de fotones
    (λ = imagen · peak), se muestrea un conteo de Poisson y se vuelve a
    normalizar. Con un peak menor llegan menos fotones al máximo y la imagen
    es más ruidosa: la relación señal/ruido en el máximo es √peak.
    """
    photons = torch.poisson(clean.clamp(min=0) * peak, generator=generator)
    return photons / peak


def apply_noise(
    clean: torch.Tensor, condition: NoiseCondition, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Aplica la condición de ruido indicada (tipo y nivel)."""
    if condition.kind == "gaussian":
        return add_gaussian_noise(clean, condition.level, generator)
    if condition.kind == "poisson":
        return add_poisson_noise(clean, condition.level, generator)
    raise ValueError(f"Tipo de ruido no soportado: {condition.kind}")


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    """Crea un generador de números aleatorios con semilla en el dispositivo dado.

    Usar generadores explícitos (y no el estado global de torch) permite que
    el ruido de validación y prueba sea idéntico en cada ejecución, sin que
    dependa de cuántos números aleatorios se consumieron antes.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator
