"""Configuración de experimentos y control de la aleatoriedad.

La configuración se lee de un archivo YAML y se convierte en dataclasses
tipadas. Así, un error de escritura en el YAML (una clave inexistente o un
tipo de ruido inválido) falla al cargar y no a mitad de un entrenamiento.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

VALID_NOISE_KINDS = ("gaussian", "poisson")


@dataclass(frozen=True)
class NoiseCondition:
    """Un tipo de ruido con su intensidad.

    Attributes:
        kind: "gaussian" (σ sobre imágenes en [0, 1]) o "poisson" (fotones en el máximo).
        level: σ para gaussiano; peak para Poisson (menor peak = más ruido).
    """

    kind: str
    level: float

    def __post_init__(self) -> None:
        if self.kind not in VALID_NOISE_KINDS:
            raise ValueError(f"Tipo de ruido inválido: {self.kind!r}; use {VALID_NOISE_KINDS}")
        if self.level <= 0:
            raise ValueError(f"El nivel de ruido debe ser positivo; se recibió {self.level}")

    @property
    def name(self) -> str:
        """Identificador legible y apto para nombres de archivo, p. ej. 'poisson_20'."""
        return f"{self.kind}_{self.level:g}"


@dataclass
class DataConfig:
    root: str = "data/fmd"
    image_types: list[str] = field(default_factory=list)
    num_fovs: int = 20
    test_fov: int = 19
    val_fov: int = 20
    patch_size: int = 128

    def __post_init__(self) -> None:
        if self.test_fov == self.val_fov:
            raise ValueError("Los campos de visión de prueba y validación deben ser distintos")

    @property
    def train_fovs(self) -> list[int]:
        """Campos de visión de entrenamiento: todos menos validación y prueba."""
        excluded = {self.test_fov, self.val_fov}
        return [fov for fov in range(1, self.num_fovs + 1) if fov not in excluded]


@dataclass
class ModelConfig:
    base_channels: int = 32
    depth: int = 3
    latent_channels: int = 32


@dataclass
class TrainConfig:
    batch_size: int = 64
    steps: int = 4000
    learning_rate: float = 1e-3
    eval_every: int = 250
    checkpoint_every: int = 1000
    val_patches: int = 256
    amp: bool = True


@dataclass
class EvalConfig:
    real_averaging: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    real_captures: int = 10
    latency_repeats: int = 20


@dataclass
class ExperimentConfig:
    seed: int = 42
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    noise_conditions: list[NoiseCondition] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Representación serializable (para guardar junto a cada experimento)."""
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Carga y valida un archivo de configuración YAML.

    Las claves desconocidas producen un TypeError en el constructor de la
    dataclass: preferimos fallar pronto a ignorar un parámetro mal escrito.
    """
    with open(path, encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    return ExperimentConfig(
        seed=raw.get("seed", 42),
        output_dir=raw.get("output_dir", "outputs"),
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
        eval=EvalConfig(**raw.get("eval", {})),
        noise_conditions=[NoiseCondition(**nc) for nc in raw.get("noise_conditions", [])],
    )


def set_seed(seed: int) -> None:
    """Fija las semillas de todas las fuentes de aleatoriedad usadas.

    Python, NumPy y PyTorch (CPU y todas las GPU) tienen generadores
    independientes; fijar solo uno no basta para reproducir un experimento.
    """
    random.seed(seed)
    # El código propio usa generadores explícitos (np.random.default_rng), pero
    # se fija también el estado global por si alguna librería lo usa.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Devuelve la GPU si está disponible; si no, la CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_info() -> dict[str, Any]:
    """Versiones y hardware de la ejecución, para que el experimento se pueda reproducir."""
    import platform

    import scipy
    import skimage

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-image": skimage.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=props.name,
            gpu_memory_gb=round(props.total_memory / 1024**3, 1),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    return info
