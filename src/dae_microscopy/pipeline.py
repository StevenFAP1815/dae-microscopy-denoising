"""Orquestación de extremo a extremo: datos → entrenamiento → evaluación → figuras.

Uso desde la línea de comandos (un solo comando reproduce el proyecto):

    python -m dae_microscopy.pipeline --config configs/default.yaml --stage all

El notebook de Colab llama a estas mismas funciones. Cada etapa es
idempotente: si un modelo ya está entrenado (existe su summary.json), se
carga en lugar de reentrenarlo. Así, si Colab se desconecta, basta con volver
a ejecutar y se retoma donde quedó.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dae_microscopy import evaluate as ev
from dae_microscopy import visualize as vz
from dae_microscopy.config import (
    ExperimentConfig,
    NoiseCondition,
    environment_info,
    get_device,
    load_config,
)
from dae_microscopy.data import ImageSet, load_clean_images, load_real_noisy_pairs
from dae_microscopy.train import load_trained_model, train_model

# Desplazamientos de semilla para el ruido sintético de evaluación (distintos
# de los de entrenamiento y validación del modelo).
TEST_NOISE_SEED_OFFSET = 100
VAL_BASELINE_SEED_OFFSET = 200

NOISY_LABEL = "Ruidosa (sin procesar)"
GAUSSIAN_LABEL = "Filtro gaussiano"
MEDIAN_LABEL = "Filtro de mediana"


def center_crop_slices(shape: tuple[int, ...], fraction: float = 0.5) -> tuple[slice, slice]:
    """Región central (fracción del alto y ancho) para ampliar detalles en las figuras."""
    height, width = shape[-2:]
    dh, dw = int(height * (1 - fraction) / 2), int(width * (1 - fraction) / 2)
    return slice(dh, height - dh), slice(dw, width - dw)


@dataclass
class Splits:
    train: ImageSet
    val: ImageSet
    test: ImageSet


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
def prepare_data(config: ExperimentConfig) -> Splits:
    """Carga las referencias limpias divididas por campo de visión (sin fugas)."""
    d = config.data
    return Splits(
        train=load_clean_images(d.root, d.image_types, d.train_fovs),
        val=load_clean_images(d.root, d.image_types, [d.val_fov]),
        test=load_clean_images(d.root, d.image_types, [d.test_fov]),
    )


# --------------------------------------------------------------------------- #
# Entrenamiento
# --------------------------------------------------------------------------- #
def run_training(
    config: ExperimentConfig,
    splits: Splits,
    device: torch.device,
    runs_dir: str | Path,
    conditions: list[NoiseCondition] | None = None,
) -> dict[str, torch.nn.Module]:
    """Entrena (o carga, si ya existe) un modelo por condición de ruido."""
    runs_dir = Path(runs_dir)
    models = {}
    for condition in conditions or config.noise_conditions:
        run_dir = runs_dir / condition.name
        if (run_dir / "summary.json").exists():
            print(f"[{condition.name}] ya entrenado: se carga {run_dir / 'best.pt'}")
            models[condition.name] = load_trained_model(run_dir / "best.pt", config, device)
            continue
        result = train_model(config, condition, splits.train.images, splits.val.images,
                             device, run_dir)
        models[condition.name] = result.model
    return models


def load_histories(runs_dir: str | Path, config: ExperimentConfig) -> dict[str, pd.DataFrame]:
    runs_dir = Path(runs_dir)
    return {
        c.name: pd.read_csv(runs_dir / c.name / "history.csv")
        for c in config.noise_conditions
        if (runs_dir / c.name / "history.csv").exists()
    }


# --------------------------------------------------------------------------- #
# Evaluación
# --------------------------------------------------------------------------- #
def _evaluate_all_methods(
    noisy_test: np.ndarray,
    clean_test: np.ndarray,
    noisy_val: np.ndarray,
    clean_val: np.ndarray,
    image_types: list[str],
    models: dict[str, torch.nn.Module],
    device: torch.device,
    labels: dict,
) -> tuple[pd.DataFrame, dict]:
    """Evalúa la entrada ruidosa, los dos baselines (ajustados en validación) y cada DAE."""
    frames = [ev.score_images(noisy_test.clip(0, 1), clean_test, image_types,
                              method=NOISY_LABEL, train_condition="-", **labels)]

    sigma, _ = ev.tune_baseline(ev.gaussian_filter_denoise, ev.GAUSSIAN_SIGMAS,
                                noisy_val, clean_val)
    size, _ = ev.tune_baseline(ev.median_filter_denoise, ev.MEDIAN_SIZES, noisy_val, clean_val)
    frames.append(ev.score_images(ev.gaussian_filter_denoise(noisy_test, sigma), clean_test,
                                  image_types, method=GAUSSIAN_LABEL, train_condition="-",
                                  **labels))
    frames.append(ev.score_images(ev.median_filter_denoise(noisy_test, size), clean_test,
                                  image_types, method=MEDIAN_LABEL, train_condition="-",
                                  **labels))

    for train_name, model in models.items():
        restored = ev.denoise_with_model(model, noisy_test, device)
        frames.append(ev.score_images(restored, clean_test, image_types, method="DAE",
                                      train_condition=train_name, **labels))
    params = {"gaussian_sigma": sigma, "median_size": size, **labels}
    return pd.concat(frames, ignore_index=True), params


def evaluate_synthetic(
    config: ExperimentConfig, splits: Splits, models: dict, device: torch.device
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluación con ruido sintético: todas las condiciones contra todos los modelos.

    Al evaluar cada modelo con todas las condiciones (no solo con la suya) se
    obtiene a la vez la tabla principal (diagonal: entrenamiento = prueba) y
    el experimento de generalización (fuera de la diagonal).
    """
    frames, params = [], []
    for i, condition in enumerate(config.noise_conditions):
        noisy_test = ev.make_noisy_set(splits.test.images, condition,
                                       config.seed + TEST_NOISE_SEED_OFFSET + i)
        noisy_val = ev.make_noisy_set(splits.val.images, condition,
                                      config.seed + VAL_BASELINE_SEED_OFFSET + i)
        scores, p = _evaluate_all_methods(
            noisy_test, splits.test.images, noisy_val, splits.val.images,
            splits.test.image_types, models, device,
            labels={"domain": "sintético", "test_condition": condition.name},
        )
        frames.append(scores)
        params.append(p)
        print(f"[evaluación sintética] {condition.name} completada")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(params)


def evaluate_real(
    config: ExperimentConfig, models: dict, device: torch.device
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluación con ruido REAL de FMD (validación externa del entrenamiento sintético).

    Los modelos nunca vieron capturas reales: se entrenaron solo con ruido
    simulado. Los baselines se ajustan con capturas reales del campo de
    validación, que tampoco se usa en prueba.
    """
    d, e = config.data, config.eval
    frames, params = [], []
    for averaged in e.real_averaging:
        noisy_test, clean_test = load_real_noisy_pairs(d.root, d.image_types, d.test_fov,
                                                       averaged, e.real_captures)
        noisy_val, clean_val = load_real_noisy_pairs(d.root, d.image_types, d.val_fov,
                                                     averaged, e.real_captures)
        label = "real_raw" if averaged == 1 else f"real_avg{averaged}"
        scores, p = _evaluate_all_methods(
            noisy_test.images, clean_test, noisy_val.images, clean_val,
            noisy_test.image_types, models, device,
            labels={"domain": "real", "test_condition": label},
        )
        frames.append(scores)
        params.append(p)
        print(f"[evaluación real] {label} completada")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(params)


def main_results_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Tabla principal: baselines y el DAE entrenado con la misma condición que se prueba."""
    matched = scores[(scores["method"] != "DAE")
                     | (scores["train_condition"] == scores["test_condition"])]
    table = ev.summarize(matched, ["test_condition", "method"])
    return table.rename(columns={"test_condition": "condition"})


def generalization_matrix(scores: pd.DataFrame, metric: str = "psnr") -> pd.DataFrame:
    """Matriz (modelo de entrenamiento × condición de prueba) de la métrica media."""
    dae = scores[scores["method"] == "DAE"]
    matrix = dae.pivot_table(index="train_condition", columns="test_condition",
                             values=metric, aggfunc="mean", sort=False)
    return matrix


def best_dae_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Para cada condición (p. ej. ruido real), baselines y el mejor modelo DAE."""
    rows = []
    for condition, group in scores.groupby("test_condition", sort=False):
        means = group.groupby(["method", "train_condition"], sort=False)["psnr"].mean()
        dae = means.loc["DAE"] if "DAE" in means.index.get_level_values(0) else None
        best_train = dae.idxmax() if dae is not None else None
        keep = group[(group["method"] != "DAE") | (group["train_condition"] == best_train)]
        summary = ev.summarize(keep, ["method", "train_condition"])
        summary.insert(0, "condition", condition)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


ABLATION_COLUMNS = ["domain", "condition", "variant", "psnr_mean", "psnr_std",
                    "ssim_mean", "ssim_std"]


def ablation_table(results_dirs: dict[str, str | Path]) -> pd.DataFrame:
    """Compara variantes del DAE (p. ej. tamaños de cuello de botella) en ruido sintético y real.

    Reúne las tablas que ya escribió run_evaluation para cada variante, así que
    no repite ninguna inferencia. El filtro gaussiano se toma de la primera
    variante como referencia: con las mismas semillas, su resultado no depende
    del modelo.

    Args:
        results_dirs: nombre de la variante -> carpeta de resultados de esa variante.
    """
    sources = (("sintético", "table_main_synthetic.csv"), ("real", "table_real_noise.csv"))
    frames = []
    for i, (variant, folder) in enumerate(results_dirs.items()):
        for domain, filename in sources:
            table = pd.read_csv(Path(folder) / filename)
            methods = ["DAE", GAUSSIAN_LABEL] if i == 0 else ["DAE"]
            table = table[table["method"].isin(methods)].copy()
            table["variant"] = np.where(table["method"] == "DAE", f"DAE {variant}",
                                        table["method"])
            table["domain"] = domain
            frames.append(table[ABLATION_COLUMNS])
    return pd.concat(frames, ignore_index=True)


def run_evaluation(
    config: ExperimentConfig,
    splits: Splits,
    models: dict,
    device: torch.device,
    results_dir: str | Path,
) -> None:
    """Ejecuta todas las evaluaciones y guarda las tablas en CSV."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    synthetic, synthetic_params = evaluate_synthetic(config, splits, models, device)
    synthetic.to_csv(results_dir / "scores_synthetic.csv", index=False)
    synthetic_params.to_csv(results_dir / "baseline_params_synthetic.csv", index=False)
    main_results_table(synthetic).to_csv(results_dir / "table_main_synthetic.csv", index=False)
    generalization_matrix(synthetic).to_csv(results_dir / "matrix_generalization_psnr.csv")
    generalization_matrix(synthetic, "ssim").to_csv(results_dir / "matrix_generalization_ssim.csv")

    real, real_params = evaluate_real(config, models, device)
    real.to_csv(results_dir / "scores_real.csv", index=False)
    real_params.to_csv(results_dir / "baseline_params_real.csv", index=False)
    best_dae_table(real).to_csv(results_dir / "table_real_noise.csv", index=False)
    generalization_matrix(real).to_csv(results_dir / "matrix_real_psnr.csv")

    any_model = next(iter(models.values()))
    latency = [ev.measure_latency(any_model, device, repeats=config.eval.latency_repeats)]
    if device.type == "cuda":  # también en CPU, para valorar su uso sin GPU
        latency.append(ev.measure_latency(any_model.to("cpu"), torch.device("cpu"),
                                          repeats=max(3, config.eval.latency_repeats // 4)))
        any_model.to(device)
    pd.DataFrame(latency).to_csv(results_dir / "latency.csv", index=False)

    (results_dir / "environment.json").write_text(
        json.dumps(environment_info(), indent=2), encoding="utf-8"
    )


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def make_figures(
    config: ExperimentConfig,
    splits: Splits,
    models: dict,
    device: torch.device,
    runs_dir: str | Path,
    results_dir: str | Path,
    figures_dir: str | Path,
) -> None:
    """Genera todas las figuras del informe a partir de los resultados guardados."""
    figures_dir = Path(figures_dir)
    results_dir = Path(results_dir)

    # 1. Exploración de datos
    vz.plot_dataset_samples(splits.test.images, splits.test.image_types,
                            figures_dir / "01_dataset_samples.png")
    vz.plot_intensity_histograms(splits.train.images, splits.train.image_types,
                                 figures_dir / "02_intensity_histograms.png")

    # 2. Condiciones de ruido sobre un mismo recorte
    crop = center_crop_slices(splits.test.images.shape)
    example = splits.test.images[0][crop]
    noisy = {c.name: ev.make_noisy_set(example[None], c, config.seed)[0]
             for c in config.noise_conditions}
    vz.plot_noise_examples(example, noisy, figures_dir / "03_noise_conditions.png")

    # 3. Curvas de entrenamiento
    vz.plot_training_curves(load_histories(runs_dir, config),
                            figures_dir / "04_training_curves.png")

    # 4. Resultados cuantitativos
    synthetic = pd.read_csv(results_dir / "scores_synthetic.csv")
    main_table = main_results_table(synthetic)
    vz.plot_metric_by_level(main_table, "psnr", figures_dir / "05_psnr_by_condition.png")
    vz.plot_metric_by_level(main_table, "ssim", figures_dir / "06_ssim_by_condition.png")
    vz.plot_generalization_matrix(generalization_matrix(synthetic),
                                  "Generalización entre condiciones de ruido (PSNR, dB)",
                                  figures_dir / "07_generalization_matrix.png")
    real = pd.read_csv(results_dir / "scores_real.csv")
    vz.plot_generalization_matrix(generalization_matrix(real),
                                  "Modelos sintéticos evaluados con ruido real (PSNR, dB)",
                                  figures_dir / "08_real_noise_matrix.png")

    # 5. Comparación cualitativa y mapas de error (una condición severa por tipo de ruido)
    params = pd.read_csv(results_dir / "baseline_params_synthetic.csv").set_index("test_condition")
    for i, condition in enumerate(config.noise_conditions):
        clean = splits.test.images[:1]
        noisy_img = ev.make_noisy_set(clean, condition,
                                      config.seed + TEST_NOISE_SEED_OFFSET + i)
        p = params.loc[condition.name]
        panels = {
            "Ruidosa": noisy_img[0].clip(0, 1),
            GAUSSIAN_LABEL: ev.gaussian_filter_denoise(noisy_img, p["gaussian_sigma"])[0],
            MEDIAN_LABEL: ev.median_filter_denoise(noisy_img, int(p["median_size"]))[0],
            "DAE": ev.denoise_with_model(models[condition.name], noisy_img, device)[0],
        }
        vz.plot_comparison(panels, clean[0], crop,
                           figures_dir / f"09_comparison_{condition.name}.png")


# --------------------------------------------------------------------------- #
# Línea de comandos
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--stage", choices=["train", "evaluate", "figures", "all"], default="all")
    args = parser.parse_args()

    config = load_config(args.config)
    out = Path(config.output_dir)
    runs_dir, results_dir, figures_dir = out / "runs", out / "results", out / "figures"
    device = get_device()
    print(f"Dispositivo: {device}")

    splits = prepare_data(config)
    models = run_training(config, splits, device, runs_dir)
    if args.stage in ("evaluate", "all"):
        run_evaluation(config, splits, models, device, results_dir)
    if args.stage in ("figures", "all"):
        make_figures(config, splits, models, device, runs_dir, results_dir, figures_dir)


if __name__ == "__main__":
    main()
