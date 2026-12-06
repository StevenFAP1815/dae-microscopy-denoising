"""Test de integración: el pipeline completo corre de principio a fin sin errores.

Usa el FMD en miniatura y un modelo diminuto para que tarde pocos segundos
en CPU. No mide calidad: comprueba que todas las piezas encajan y que se
generan todas las tablas y figuras que necesita el informe.
"""

from pathlib import Path

import pandas as pd
import torch

from dae_microscopy import pipeline as pl
from dae_microscopy import visualize as vz
from dae_microscopy.config import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    ModelConfig,
    NoiseCondition,
    TrainConfig,
    load_config,
)
from tests.conftest import FAKE_TYPES


def test_full_pipeline_runs_end_to_end(fake_fmd_root: Path, tmp_path: Path) -> None:
    config = ExperimentConfig(
        seed=0,
        data=DataConfig(root=str(fake_fmd_root), image_types=FAKE_TYPES, patch_size=32),
        model=ModelConfig(base_channels=4, depth=2, latent_channels=4),
        train=TrainConfig(batch_size=4, steps=4, eval_every=2, checkpoint_every=2,
                          val_patches=4, amp=False),
        eval=EvalConfig(real_averaging=[1, 2], real_captures=2, latency_repeats=2),
        noise_conditions=[NoiseCondition("gaussian", 0.1), NoiseCondition("poisson", 20)],
    )
    device = torch.device("cpu")
    runs, results, figures = tmp_path / "runs", tmp_path / "results", tmp_path / "figures"

    splits = pl.prepare_data(config)
    models = pl.run_training(config, splits, device, runs)
    pl.run_evaluation(config, splits, models, device, results)
    pl.make_figures(config, splits, models, device, runs, results, figures)

    for name in ("table_main_synthetic.csv", "matrix_generalization_psnr.csv",
                 "table_real_noise.csv", "latency.csv", "environment.json"):
        assert (results / name).exists(), name
    assert len(list(figures.glob("*.png"))) == 8 + len(config.noise_conditions)

    # La matriz de generalización es completa: cada modelo con cada condición.
    matrix = pd.read_csv(results / "matrix_generalization_psnr.csv", index_col=0)
    assert matrix.shape == (2, 2)

    # Idempotencia: al relanzar, los modelos se cargan sin reentrenar.
    history_mtime = (runs / "gaussian_0.1" / "history.csv").stat().st_mtime
    pl.run_training(config, splits, device, runs)
    assert (runs / "gaussian_0.1" / "history.csv").stat().st_mtime == history_mtime

    # Ablación: la tabla combina variantes a partir de los resultados ya guardados.
    table = pl.ablation_table({"L4": results, "L4 copia": results})
    assert list(table.columns) == pl.ABLATION_COLUMNS
    assert set(table["variant"]) == {"DAE L4", "DAE L4 copia", pl.GAUSSIAN_LABEL}
    assert set(table["domain"]) == {"sintético", "real"}
    # Sintético: 2 condiciones × 3 variantes; real: 2 niveles de promediado × 3 variantes.
    assert len(table) == 2 * 3 + 2 * 3
    vz.plot_ablation(table, figures / "10_ablation.png")
    assert (figures / "10_ablation.png").exists()


def test_ablation_config_changes_only_the_bottleneck() -> None:
    """La ablación es válida solo si cambia un único factor respecto a la configuración base."""
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    base = load_config(configs_dir / "default.yaml").to_dict()
    ablation = load_config(configs_dir / "ablation_latent64.yaml").to_dict()
    assert ablation["model"]["latent_channels"] == 64
    assert ablation["output_dir"] != base["output_dir"]  # no pisa los resultados base
    for config in (base, ablation):
        config["model"].pop("latent_channels")
        config.pop("output_dir")
    assert ablation == base
