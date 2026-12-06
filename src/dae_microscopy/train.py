"""Bucle de entrenamiento del DAE.

Cada paso del entrenamiento:
  1. recorta un lote de parches limpios en la GPU (GpuPatchSampler),
  2. les añade ruido nuevo de la condición elegida (también en la GPU),
  3. la red reconstruye el parche limpio desde el ruidoso,
  4. se minimiza el error cuadrático medio (MSE) entre la reconstrucción y el original.

Como el ruido es distinto en cada paso, la red nunca ve dos veces la misma
entrada: no puede memorizar el ruido y tiene que aprender la estructura de
las imágenes (Vincent et al., 2008).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from dae_microscopy.config import ExperimentConfig, NoiseCondition, set_seed
from dae_microscopy.data import GpuPatchSampler, extract_fixed_patches
from dae_microscopy.model import ConvDAE, count_parameters
from dae_microscopy.noise import apply_noise, make_generator

# Semillas derivadas para cada fuente de aleatoriedad. Al separarlas, cambiar
# por ejemplo el número de pasos no altera los parches de validación.
VAL_PATCH_SEED_OFFSET = 1
VAL_NOISE_SEED_OFFSET = 2


@dataclass
class TrainResult:
    model: ConvDAE
    history: pd.DataFrame
    run_dir: Path
    best_val_loss: float


def build_model(config: ExperimentConfig) -> ConvDAE:
    m = config.model
    return ConvDAE(m.base_channels, m.depth, m.latent_channels)


def psnr_from_mse(mse: float, data_range: float = 1.0) -> float:
    """PSNR en dB a partir del MSE: 10·log10(MAX² / MSE)."""
    return float("inf") if mse == 0 else 10.0 * math.log10(data_range**2 / mse)


def _make_validation_batch(
    val_images: np.ndarray,
    condition: NoiseCondition,
    config: ExperimentConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Parches de validación fijos, con ruido fijo (semilla), ya en la GPU."""
    patches = extract_fixed_patches(
        val_images,
        config.train.val_patches,
        config.data.patch_size,
        seed=config.seed + VAL_PATCH_SEED_OFFSET,
    )
    clean = torch.from_numpy(patches).unsqueeze(1).to(device)
    generator = make_generator(config.seed + VAL_NOISE_SEED_OFFSET, device)
    noisy = apply_noise(clean, condition, generator)
    return noisy, clean


@torch.no_grad()
def _validate(
    model: nn.Module, noisy: torch.Tensor, clean: torch.Tensor, batch_size: int
) -> float:
    """MSE medio sobre los parches de validación (sin gradientes ni BatchNorm en modo train)."""
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(noisy), batch_size):
        pred = model(noisy[start : start + batch_size]).float().clamp(0, 1)
        target = clean[start : start + batch_size]
        total += nn.functional.mse_loss(pred, target, reduction="sum").item()
        count += target.numel()
    model.train()
    return total / count


def _save_checkpoint(path: Path, model: nn.Module, step: int, config: ExperimentConfig) -> None:
    torch.save({"model_state": model.state_dict(), "step": step, "config": config.to_dict()}, path)


def train_model(
    config: ExperimentConfig,
    condition: NoiseCondition,
    train_images: np.ndarray,
    val_images: np.ndarray,
    device: torch.device,
    run_dir: str | Path,
) -> TrainResult:
    """Entrena un DAE para una condición de ruido y guarda historial y checkpoints.

    Args:
        train_images: referencias limpias de entrenamiento (N, H, W) en [0, 1].
        val_images: referencias limpias de validación (M, H, W) en [0, 1].
        run_dir: carpeta del experimento (p. ej. en Google Drive para que persista).

    Archivos generados en run_dir:
        history.csv  pérdidas, PSNR de validación, tasa de aprendizaje y rendimiento
        best.pt      pesos con la menor pérdida de validación
        last.pt      últimos pesos (para retomar o inspeccionar)
        summary.json resumen del entrenamiento
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)
    tc = config.train
    use_amp = tc.amp and device.type == "cuda"

    if device.type == "cuda":
        # cuDNN prueba varios algoritmos de convolución y elige el más rápido
        # para este tamaño de entrada. Acelera, a cambio de un determinismo
        # no estricto en GPU (compromiso documentado en D3).
        torch.backends.cudnn.benchmark = True

    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tc.learning_rate)
    # Decaimiento coseno: tasa alta al principio para avanzar rápido y baja
    # al final para afinar sin oscilar alrededor del mínimo.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc.steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    loss_fn = nn.MSELoss()

    sampler = GpuPatchSampler(train_images, config.data.patch_size, device)
    generator = make_generator(config.seed, device)
    val_noisy, val_clean = _make_validation_batch(val_images, condition, config, device)

    history: list[dict] = []
    best_val = float("inf")
    running_loss, running_steps = 0.0, 0
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    window_start = time.perf_counter()

    for step in range(1, tc.steps + 1):
        clean = sampler.sample(tc.batch_size, generator)
        noisy = apply_noise(clean, condition, generator)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model(noisy)
        # La pérdida se calcula en float32: el MSE de imágenes bien reconstruidas
        # es muy pequeño y en float16 perdería precisión.
        loss = loss_fn(pred.float(), clean)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # Se acumula el tensor sin llamar a .item(): .item() obliga a la CPU a
        # esperar a la GPU en cada paso (sincronización) y reduce el rendimiento.
        # El valor se lee solo al registrar.
        running_loss = running_loss + loss.detach()
        running_steps += 1

        if step % tc.eval_every == 0 or step == tc.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()  # medir tiempo real, no solo el encolado de kernels
            elapsed = time.perf_counter() - window_start
            train_loss = float(running_loss) / running_steps
            val_loss = _validate(model, val_noisy, val_clean, tc.batch_size)
            history.append(
                {
                    "step": step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_psnr": psnr_from_mse(val_loss),
                    "lr": scheduler.get_last_lr()[0],
                    "patches_per_s": running_steps * tc.batch_size / elapsed,
                }
            )
            print(
                f"[{condition.name}] paso {step:>5}/{tc.steps}  "
                f"train {train_loss:.5f}  val {val_loss:.5f}  "
                f"PSNR {history[-1]['val_psnr']:.2f} dB  "
                f"{history[-1]['patches_per_s']:.0f} parches/s"
            )
            if val_loss < best_val:
                best_val = val_loss
                _save_checkpoint(run_dir / "best.pt", model, step, config)
            running_loss, running_steps = 0.0, 0
            window_start = time.perf_counter()

        if step % tc.checkpoint_every == 0:
            _save_checkpoint(run_dir / "last.pt", model, step, config)

    _save_checkpoint(run_dir / "last.pt", model, tc.steps, config)
    history_df = pd.DataFrame(history)
    history_df.to_csv(run_dir / "history.csv", index=False)
    summary = {
        "condition": condition.name,
        "steps": tc.steps,
        "best_val_loss": best_val,
        "best_val_psnr": psnr_from_mse(best_val),
        "parameters": count_parameters(model),
        "compression_ratio": model.compression_ratio(),
        "device": str(device),
        "amp": use_amp,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Se devuelve el mejor modelo (no el último): es el que se evaluará.
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model_state"])
    model.eval()
    return TrainResult(model, history_df, run_dir, best_val)


def load_trained_model(checkpoint: str | Path, config: ExperimentConfig, device: torch.device):
    """Carga un modelo entrenado desde un checkpoint en modo evaluación."""
    model = build_model(config).to(device)
    state = torch.load(checkpoint, map_location=device)["model_state"]
    model.load_state_dict(state)
    model.eval()
    return model


def overfit_single_batch(
    config: ExperimentConfig,
    condition: NoiseCondition,
    images: np.ndarray,
    device: torch.device,
    steps: int = 300,
    batch_size: int = 8,
) -> list[float]:
    """Prueba de cordura: la red debe poder memorizar un único lote fijo.

    Si la pérdida no se acerca a cero con un lote pequeño y siempre igual, hay
    un error en el modelo, la pérdida o los datos (Karpathy, 2019). Es más
    barato detectarlo aquí que tras horas de entrenamiento.
    """
    set_seed(config.seed)
    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.learning_rate)
    generator = make_generator(config.seed, device)
    sampler = GpuPatchSampler(images, config.data.patch_size, device)
    clean = sampler.sample(batch_size, generator)
    noisy = apply_noise(clean, condition, generator)  # mismo ruido en todos los pasos

    losses = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(noisy), clean)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses
