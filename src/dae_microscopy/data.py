"""Descarga, verificación y carga del dataset FMD.

Estructura en disco de FMD (Zhang et al., 2019):

    root/<tipo>/gt/<fov>/avg50.png        referencia limpia (promedio de 50 capturas)
    root/<tipo>/raw/<fov>/*.png           50 capturas ruidosas reales
    root/<tipo>/avg{2,4,8,16}/<fov>/*.png promedios de 2..16 capturas (menos ruido)
    root/test_mix/{gt,raw,avg*}/*.png     conjunto de prueba mixto oficial

Decisión de rendimiento (ver docs/decisions.md, D3): las referencias limpias
de entrenamiento (unas 200 imágenes de 512x512, ~50 MB) caben de sobra en la
memoria de la GPU. Por eso se cargan una sola vez y los parches se recortan
directamente en la GPU, sin DataLoader ni lecturas de disco por lote: la GPU
nunca espera por datos.
"""

from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from skimage import io

# Identificadores de Google Drive publicados por los autores de FMD
# (script download_dataset.sh del repositorio oficial).
FMD_GDRIVE_IDS: dict[str, str] = {
    "Confocal_BPAE_B": "1juaumcGn5QlFRXRQyrqfbZBhF7oX__iW",
    "Confocal_BPAE_G": "1Zofz11VmI1JfRIMF7rq40RVjpzM6A9vg",
    "Confocal_BPAE_R": "1QoD_vMvFdFg7yREfen3t-SGLFcnLg9YQ",
    "Confocal_FISH": "1SxmsythWfxnfKJfGWpT_7Adebi8jUK98",
    "Confocal_MICE": "11aflcrcatFRkv7EabjWjdlpT0DYRbUDZ",
    "TwoPhoton_BPAE_B": "1yVD_H_ZfNNSma5vtHZM_DTnSv1Bo1tfk",
    "TwoPhoton_BPAE_G": "125nqTfQQG1-YVUs256b2vTwt4aUNCgBt",
    "TwoPhoton_BPAE_R": "1rwxG6LYcKeiBKNT3Oq9lvwKu8mV3rz9P",
    "TwoPhoton_MICE": "1lhsFAlXsXk26yqHzT0_-3R8MUb7G0NVa",
    "WideField_BPAE_B": "19rl8zFzfXIZ2drgodCGutLPLzL4kJq6d",
    "WideField_BPAE_G": "1H67O6GqIkIlQSX-n0vfMWGPwmd4zOHQr",
    "WideField_BPAE_R": "19HXb2Ftrb-M7Lr9ZlHWMcnNT0Sbu85YL",
    "test_mix": "13bAS6Ipuk2xZkF99FTdanJ3fenvA3QDj",
}

# Niveles de ruido real de FMD: número de capturas promediadas -> carpeta.
REAL_NOISE_FOLDERS: dict[int, str] = {1: "raw", 2: "avg2", 4: "avg4", 8: "avg8", 16: "avg16"}
CLEAN_FILENAME = "avg50.png"


# --------------------------------------------------------------------------- #
# Descarga
# --------------------------------------------------------------------------- #
def download_fmd(root: str | Path, image_types: list[str], include_test_mix: bool = True) -> None:
    """Descarga y extrae las configuraciones de FMD indicadas.

    Es idempotente: si la carpeta de un tipo ya existe, no se vuelve a
    descargar. Esto ahorra tiempo y ancho de banda al reiniciar Colab.
    """
    import gdown  # import local: solo se necesita para descargar

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    names = list(image_types) + (["test_mix"] if include_test_mix else [])

    for name in names:
        if (root / name).is_dir():
            print(f"[FMD] {name}: ya existe, se omite")
            continue
        tar_path = root / f"{name}.tar"
        print(f"[FMD] Descargando {name}...")
        gdown.download(id=FMD_GDRIVE_IDS[name], output=str(tar_path), quiet=False)
        if not tar_path.exists():
            raise RuntimeError(
                f"No se pudo descargar {name}. Google Drive limita las descargas de archivos "
                "populares; si persiste, añada la carpeta compartida de FMD a su Drive y "
                "copie los .tar desde Drive (ver README)."
            )
        _safe_extract(tar_path, root)
        tar_path.unlink()  # liberar espacio en el disco de Colab


def _safe_extract(tar_path: Path, destination: Path) -> None:
    """Extrae un .tar rechazando rutas que escapen del destino (seguridad)."""
    with tarfile.open(tar_path) as archive:
        destination = destination.resolve()
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination not in target.parents and target != destination:
                raise RuntimeError(f"Ruta insegura en el archivo: {member.name}")
        archive.extractall(destination)  # noqa: S202 (miembros verificados arriba)


# --------------------------------------------------------------------------- #
# Rutas y lectura
# --------------------------------------------------------------------------- #
def clean_path(root: str | Path, image_type: str, fov: int) -> Path:
    """Ruta de la referencia limpia de un campo de visión."""
    return Path(root) / image_type / "gt" / str(fov) / CLEAN_FILENAME


def real_noisy_paths(root: str | Path, image_type: str, fov: int, averaged: int) -> list[Path]:
    """Rutas de las capturas reales de un campo de visión con un nivel de promediado."""
    folder = Path(root) / image_type / REAL_NOISE_FOLDERS[averaged] / str(fov)
    return sorted(folder.glob("*.png"))


def load_image(path: str | Path) -> np.ndarray:
    """Lee una imagen y la devuelve en escala de grises float32 normalizada a [0, 1].

    La normalización usa el máximo del tipo de dato (255 para 8 bits), no el
    máximo de cada imagen: así se conserva la intensidad relativa entre
    imágenes, que en fluorescencia tiene significado físico.
    """
    image = io.imread(path)
    if image.ndim == 3:  # RGB(A) -> luminancia (ITU-R BT.601), como en el código original
        image = image[..., :3] @ np.array([0.2989, 0.5870, 0.1140])
        max_value = 255.0
    else:
        max_value = float(np.iinfo(image.dtype).max) if image.dtype.kind in "ui" else 1.0
    return (image / max_value).astype(np.float32)


@dataclass
class ImageSet:
    """Imágenes apiladas con sus metadatos de origen (para trazabilidad)."""

    images: np.ndarray  # (N, H, W) float32 en [0, 1]
    image_types: list[str]
    fovs: list[int]

    def __len__(self) -> int:
        return len(self.images)


def load_clean_images(root: str | Path, image_types: list[str], fovs: list[int]) -> ImageSet:
    """Carga las referencias limpias de los tipos y campos de visión dados."""
    images, types_out, fovs_out = [], [], []
    for image_type in image_types:
        for fov in fovs:
            images.append(load_image(clean_path(root, image_type, fov)))
            types_out.append(image_type)
            fovs_out.append(fov)
    return ImageSet(np.stack(images), types_out, fovs_out)


def load_real_noisy_pairs(
    root: str | Path, image_types: list[str], fov: int, averaged: int, captures: int
) -> tuple[ImageSet, np.ndarray]:
    """Carga pares (captura real ruidosa, referencia limpia) para evaluar con ruido real.

    Args:
        averaged: número de capturas promediadas (1 = captura cruda, la más ruidosa).
        captures: cuántas capturas por tipo usar (las primeras, en orden fijo).

    Returns:
        (ImageSet de capturas ruidosas, array de referencias limpias alineado).
    """
    noisy, clean, types_out, fovs_out = [], [], [], []
    for image_type in image_types:
        reference = load_image(clean_path(root, image_type, fov))
        for path in real_noisy_paths(root, image_type, fov, averaged)[:captures]:
            noisy.append(load_image(path))
            clean.append(reference)
            types_out.append(image_type)
            fovs_out.append(fov)
    return ImageSet(np.stack(noisy), types_out, fovs_out), np.stack(clean)


# --------------------------------------------------------------------------- #
# Verificación
# --------------------------------------------------------------------------- #
def verify_dataset(root: str | Path, image_types: list[str], num_fovs: int) -> dict[str, dict]:
    """Comprueba que cada tipo tiene todas sus referencias y capturas.

    Returns:
        Diccionario por tipo con el número de referencias limpias, el número de
        capturas crudas, la forma y el tipo de dato de una referencia.
    """
    report: dict[str, dict] = {}
    for image_type in image_types:
        clean_files = [clean_path(root, image_type, fov) for fov in range(1, num_fovs + 1)]
        missing = [str(p) for p in clean_files if not p.exists()]
        raw_count = sum(
            len(real_noisy_paths(root, image_type, fov, 1)) for fov in range(1, num_fovs + 1)
        )
        sample = io.imread(clean_files[0]) if not missing else None
        report[image_type] = {
            "clean_images": num_fovs - len(missing),
            "raw_captures": raw_count,
            "shape": None if sample is None else tuple(sample.shape),
            "dtype": None if sample is None else str(sample.dtype),
            "missing": missing,
        }
    return report


# --------------------------------------------------------------------------- #
# Parches
# --------------------------------------------------------------------------- #
class GpuPatchSampler:
    """Recorta parches aleatorios de imágenes que residen en la GPU.

    Cada llamada a `sample` produce un lote nuevo de parches con aumento de
    datos geométrico (rotaciones de 90° y volteos), que no altera la física
    de la imagen: la microscopía no tiene una orientación preferida.
    """

    def __init__(self, images: np.ndarray, patch_size: int, device: torch.device) -> None:
        if images.ndim != 3:
            raise ValueError(f"Se esperaba (N, H, W); se recibió {images.shape}")
        _, height, width = images.shape
        if patch_size > min(height, width):
            raise ValueError("El parche no puede ser mayor que la imagen")
        self.images = torch.from_numpy(images).to(device)
        self.patch_size = patch_size
        self.device = device

    def sample(self, batch_size: int, generator: torch.Generator) -> torch.Tensor:
        """Devuelve un lote (B, 1, P, P) de parches limpios.

        Implementación vectorizada: en lugar de recortar parche por parche
        (un bucle de Python con B operaciones pequeñas en la GPU), se
        construyen las coordenadas de todos los píxeles y se extraen con una
        sola indexación avanzada.
        """
        n, height, width = self.images.shape
        p = self.patch_size
        gen_device = generator.device

        def randint(high: int) -> torch.Tensor:
            values = torch.randint(0, high, (batch_size,), generator=generator, device=gen_device)
            return values.to(self.device)

        idx, top, left = randint(n), randint(height - p + 1), randint(width - p + 1)

        offsets = torch.arange(p, device=self.device)
        rows = (top[:, None] + offsets)[:, :, None]  # (B, P, 1)
        cols = (left[:, None] + offsets)[:, None, :]  # (B, 1, P)
        patches = self.images[idx[:, None, None], rows, cols]  # (B, P, P)

        # Aumento de datos: una rotación de 90°·k por lote y volteo horizontal por muestra.
        k = int(torch.randint(0, 4, (1,), generator=generator, device=gen_device))
        patches = torch.rot90(patches, k, dims=(1, 2))
        flip = torch.rand(batch_size, generator=generator, device=gen_device) < 0.5
        flip = flip.to(self.device)[:, None, None]
        patches = torch.where(flip, patches.flip(-1), patches)
        return patches.unsqueeze(1).contiguous()


def extract_fixed_patches(
    images: np.ndarray, num_patches: int, patch_size: int, seed: int
) -> np.ndarray:
    """Extrae un conjunto fijo de parches (validación reproducible).

    A diferencia del entrenamiento, la validación debe ser idéntica en cada
    evaluación para que las curvas sean comparables entre épocas y modelos.
    """
    rng = np.random.default_rng(seed)
    n, height, width = images.shape
    patches = np.empty((num_patches, patch_size, patch_size), dtype=np.float32)
    for i in range(num_patches):
        j = rng.integers(n)
        top = rng.integers(height - patch_size + 1)
        left = rng.integers(width - patch_size + 1)
        patches[i] = images[j, top : top + patch_size, left : left + patch_size]
    return patches
