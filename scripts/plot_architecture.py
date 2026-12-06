"""Dibuja el esquema de la arquitectura del DAE a partir de la configuración.

Las dimensiones se calculan con el modelo real (no se escriben a mano), de modo
que la figura siempre coincide con el código:

    python scripts/plot_architecture.py --config configs/default.yaml
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from dae_microscopy.config import load_config  # noqa: E402
from dae_microscopy.train import build_model  # noqa: E402

NAVY, CYAN, GOLD, GRAY = "#004077", "#00A3D1", "#FECC00", "#4C4C4C"


def feature_shapes(model: torch.nn.Module, size: int) -> list[tuple[str, int, int]]:
    """(etiqueta, canales, lado) de cada etapa, medidos con una pasada real del modelo."""
    shapes = []
    x = torch.zeros(1, 1, size, size)
    with torch.no_grad():
        for i, layer in enumerate(model.encoder):
            x = layer(x)
            if i == 0 or isinstance(layer, torch.nn.Sequential) and len(layer) == 6:
                shapes.append(("codificador", x.shape[1], x.shape[-1]))
        z = model.to_latent(x)
        shapes.append(("código latente", z.shape[1], z.shape[-1]))
        y = model.from_latent(z)
        for layer in model.decoder:
            y = layer(y)
            if isinstance(layer, torch.nn.Sequential):
                shapes.append(("decodificador", y.shape[1], y.shape[-1]))
        y = model.head(y)
        shapes.append(("salida", y.shape[1], y.shape[-1]))
    return shapes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--size", type=int, default=128, help="lado del parche de entrada")
    parser.add_argument("--out", default="outputs/figures/00_architecture.png")
    args = parser.parse_args()

    config = load_config(args.config)
    model = build_model(config).eval()
    stages = [("entrada", 1, args.size), *feature_shapes(model, args.size)]

    fig, ax = plt.subplots(figsize=(13, 4.6))
    x = 0.0
    centers = []
    for label, channels, side in stages:
        height = 0.6 + 2.6 * side / args.size  # alto proporcional a la resolución
        width = 0.25 + 0.55 * (channels / 256) ** 0.5  # ancho creciente con los canales
        color = (
            GOLD
            if label == "código latente"
            else (CYAN if label in ("entrada", "salida") else NAVY)
        )
        ax.add_patch(Rectangle((x, -height / 2), width, height, color=color, alpha=0.9))
        ax.text(
            x + width / 2,
            height / 2 + 0.12,
            f"{channels}\n{side}×{side}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=GRAY,
        )
        centers.append((x, x + width))
        x += width + 0.55
    for (_, right), (left, _) in zip(centers[:-1], centers[1:], strict=True):
        ax.add_patch(
            FancyArrowPatch(
                (right + 0.05, 0), (left - 0.05, 0), arrowstyle="-|>", mutation_scale=12, color=GRAY
            )
        )
    n_enc = sum(1 for s in stages if s[0] == "codificador")
    latent_i = 1 + n_enc
    ratio = f"{model.compression_ratio():.2f}".replace(".", ",")
    groups = [  # (primera etapa, última etapa, texto, color)
        (1, n_enc, "Codificador\nconvoluciones 3×3, reducción con paso 2", NAVY),
        (latent_i, latent_i, f"Cuello de\nbotella 1×1\nrazón {ratio}", "#8A6A00"),
        (latent_i + 1, len(stages) - 2, "Decodificador\nbilineal ×2, conv. 3×3", NAVY),
    ]
    for first, last, text, color in groups:
        left, right = centers[first][0], centers[last][1]
        ax.plot([left, left, right, right], [-1.95, -2.05, -2.05, -1.95], color=color, lw=1.2)
        ax.text((left + right) / 2, -2.2, text, ha="center", va="top", fontsize=10, color=color)
    ax.set_xlim(-0.3, x)
    ax.set_ylim(-3.0, 2.7)
    ax.axis("off")
    ax.set_title(
        f"DAE convolucional sin conexiones de salto · "
        f"{sum(p.numel() for p in model.parameters()):,} parámetros".replace(",", " "),
        fontsize=13,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Figura guardada: {out}")


if __name__ == "__main__":
    main()
