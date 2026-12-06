"""Datos de prueba compartidos: un FMD en miniatura con la misma estructura de carpetas.

Los tests no deben depender de descargar varios GB: se genera una réplica
diminuta (imágenes de 64x64) con la estructura real del dataset.
"""

from pathlib import Path

import numpy as np
import pytest
from skimage import io

FAKE_TYPES = ["Confocal_FISH", "WideField_BPAE_B"]
FAKE_FOVS = 20
FAKE_SIZE = 64
FAKE_CAPTURES = 3


@pytest.fixture(scope="session")
def fake_fmd_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("fmd")
    rng = np.random.default_rng(0)
    for image_type in FAKE_TYPES:
        for fov in range(1, FAKE_FOVS + 1):
            clean = rng.integers(0, 200, (FAKE_SIZE, FAKE_SIZE), dtype=np.uint8)
            gt_dir = root / image_type / "gt" / str(fov)
            gt_dir.mkdir(parents=True)
            io.imsave(gt_dir / "avg50.png", clean, check_contrast=False)
            for folder in ("raw", "avg2"):
                noisy_dir = root / image_type / folder / str(fov)
                noisy_dir.mkdir(parents=True)
                for k in range(FAKE_CAPTURES):
                    noisy = np.clip(clean + rng.integers(0, 50, clean.shape), 0, 255)
                    io.imsave(noisy_dir / f"{k}.png", noisy.astype(np.uint8),
                              check_contrast=False)
    return root
