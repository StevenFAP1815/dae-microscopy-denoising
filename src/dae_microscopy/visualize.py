"""Figuras de resultados.

Convenciones (Rougier et al., 2014):
* Las imágenes que se comparan comparten escala de intensidad (vmin/vmax):
  si cada panel se reescalara por separado, las diferencias serían engañosas.
* Mapas de error con barra de color y paleta perceptualmente uniforme.
* Cada función guarda la figura en PNG a 300 ppp y la devuelve, para que el
  informe use exactamente las figuras que genera el código.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: funciona igual en Colab, en local y en CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dae_microscopy.evaluate import psnr  # noqa: E402

DPI = 300
plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "figure.dpi": 100})


def _save(fig: plt.Figure, path: str | Path | None) -> plt.Figure:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    return fig


def _show_image(ax: plt.Axes, image: np.ndarray, title: str, vmax: float) -> None:
    ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")


def plot_dataset_samples(
    images: np.ndarray, image_types: list[str], path: str | Path | None = None
) -> plt.Figure:
    """Una referencia limpia por tipo de microscopio/muestra (exploración de datos)."""
    n = len(images)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, image, name in zip(axes.flat, images, image_types, strict=False):
        # Aquí cada panel usa su propio máximo (percentil 99.5): son muestras
        # distintas y el objetivo es ver su estructura, no comparar intensidades.
        _show_image(ax, image, name.replace("_", " "), float(np.percentile(image, 99.5)))
    fig.tight_layout()
    return _save(fig, path)


def plot_intensity_histograms(
    images: np.ndarray, image_types: list[str], path: str | Path | None = None
) -> plt.Figure:
    """Distribución de intensidades por tipo: muestra el rango dinámico de cada modalidad."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in dict.fromkeys(image_types):
        values = images[[t == name for t in image_types]].ravel()
        ax.hist(values, bins=100, range=(0, 1), histtype="step", density=True, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("Intensidad normalizada")
    ax.set_ylabel("Densidad (escala log)")
    ax.set_title("Distribución de intensidades de las referencias limpias")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return _save(fig, path)


def plot_noise_examples(
    clean: np.ndarray, noisy_by_condition: dict[str, np.ndarray], path: str | Path | None = None
) -> plt.Figure:
    """Un mismo recorte con cada condición de ruido, con su PSNR respecto al original."""
    n = len(noisy_by_condition) + 1
    fig, axes = plt.subplots(1, n, figsize=(2.8 * n, 3.2))
    vmax = float(np.percentile(clean, 99.5))
    _show_image(axes[0], clean, "Limpia", vmax)
    for ax, (name, noisy) in zip(axes[1:], noisy_by_condition.items(), strict=True):
        _show_image(ax, noisy, f"{name}\n{psnr(noisy.clip(0, 1), clean):.1f} dB", vmax)
    fig.tight_layout()
    return _save(fig, path)


def plot_training_curves(
    histories: dict[str, pd.DataFrame], path: str | Path | None = None
) -> plt.Figure:
    """Pérdida de entrenamiento/validación y PSNR de validación por paso."""
    fig, (ax_loss, ax_psnr) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, history in histories.items():
        line = ax_loss.plot(history["step"], history["train_loss"], label=f"{name} (train)")
        ax_loss.plot(
            history["step"], history["val_loss"], "--", color=line[0].get_color(),
            label=f"{name} (val)",
        )
        ax_psnr.plot(history["step"], history["val_psnr"], label=name)
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("Paso de entrenamiento")
    ax_loss.set_ylabel("MSE (escala log)")
    ax_loss.set_title("Curvas de pérdida")
    ax_loss.legend(fontsize=7, ncol=2)
    ax_psnr.set_xlabel("Paso de entrenamiento")
    ax_psnr.set_ylabel("PSNR de validación (dB)")
    ax_psnr.set_title("PSNR de validación")
    ax_psnr.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_comparison(
    panels: dict[str, np.ndarray],
    clean: np.ndarray,
    crop: tuple[slice, slice] | None = None,
    path: str | Path | None = None,
) -> plt.Figure:
    """Compara métodos sobre la misma imagen: fila de imágenes y fila de mapas de error.

    Args:
        panels: nombre del método -> imagen restaurada (incluir la ruidosa).
        crop: región ampliada opcional, para que se aprecien los detalles finos.
    """
    crop = crop or (slice(None), slice(None))
    images = {**panels, "Referencia limpia": clean}
    n = len(images)
    vmax = float(np.percentile(clean, 99.5))
    errors = {name: np.abs(img - clean)[crop] for name, img in panels.items()}
    err_max = max(float(np.percentile(e, 99.5)) for e in errors.values())

    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.4))
    for col, (name, image) in enumerate(images.items()):
        title = name if name == "Referencia limpia" else f"{name}\n{psnr(image, clean):.2f} dB"
        _show_image(axes[0, col], image[crop], title, vmax)
        if name in errors:
            im = axes[1, col].imshow(errors[name], cmap="magma", vmin=0, vmax=err_max)
            axes[1, col].set_title("|error|")
        axes[1, col].axis("off")
    fig.colorbar(im, ax=axes[1, :].tolist(), shrink=0.8, label="Error absoluto")
    return _save(fig, path)


def plot_metric_by_level(
    summary: pd.DataFrame, metric: str = "psnr", path: str | Path | None = None
) -> plt.Figure:
    """Barras de la métrica media (± desviación) por método y condición de ruido.

    Espera columnas: condition, method, <metric>_mean, <metric>_std.
    """
    conditions = list(dict.fromkeys(summary["condition"]))
    methods = list(dict.fromkeys(summary["method"]))
    width = 0.8 / len(methods)
    x = np.arange(len(conditions))
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(conditions)), 4.8))
    for i, method in enumerate(methods):
        rows = summary[summary["method"] == method].set_index("condition").loc[conditions]
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width, rows[f"{metric}_mean"], width,
            yerr=rows[f"{metric}_std"], capsize=2, label=method,
        )
    ax.set_xticks(x, conditions, rotation=20)
    ax.set_ylabel(f"{metric.upper()} {'(dB)' if metric == 'psnr' else ''}")
    ax.set_title(f"{metric.upper()} en el conjunto de prueba por condición de ruido")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def plot_ablation(table: pd.DataFrame, path: str | Path | None = None) -> plt.Figure:
    """PSNR por condición para cada variante, con un panel por dominio (sintético y real).

    Espera las columnas de pipeline.ablation_table: domain, condition, variant, psnr_mean.
    Se usan líneas (no barras) porque lo que interesa es la forma de la curva:
    si una variante se estanca cuando la entrada mejora.
    """
    domains = list(dict.fromkeys(table["domain"]))
    fig, axes = plt.subplots(1, len(domains), figsize=(6.5 * len(domains), 4.8), squeeze=False)
    for ax, domain in zip(axes[0], domains, strict=True):
        subset = table[table["domain"] == domain]
        conditions = list(dict.fromkeys(subset["condition"]))
        for variant, rows in subset.groupby("variant", sort=False):
            rows = rows.set_index("condition").loc[conditions]
            ax.errorbar(range(len(conditions)), rows["psnr_mean"], yerr=rows["psnr_std"],
                        marker="o", capsize=3, label=variant)
        ax.set_xticks(range(len(conditions)), conditions, rotation=25, ha="right")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"Ruido {domain}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Ablación: tamaño del cuello de botella")
    fig.tight_layout()
    return _save(fig, path)


def plot_generalization_matrix(
    matrix: pd.DataFrame, title: str, path: str | Path | None = None
) -> plt.Figure:
    """Mapa de calor: filas = condición de entrenamiento, columnas = condición de prueba."""
    fig, ax = plt.subplots(figsize=(1.3 * matrix.shape[1] + 3, 0.7 * matrix.shape[0] + 2))
    im = ax.imshow(matrix.values, cmap="viridis")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=35, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_xlabel("Condición de prueba")
    ax.set_ylabel("Modelo entrenado con")
    ax.set_title(title)
    threshold = np.nanmean(matrix.values)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.values[i, j]
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=9,
                    color="black" if value > threshold else "white")
    fig.colorbar(im, ax=ax, label="PSNR (dB)")
    fig.tight_layout()
    return _save(fig, path)
