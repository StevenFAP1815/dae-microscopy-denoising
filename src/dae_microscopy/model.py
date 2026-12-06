"""Arquitectura del Denoising Autoencoder (DAE) convolucional.

Esquema (con depth = 3, base_channels = C, latent_channels = L):

    entrada (1, H, W)
      └ bloque C ─ ↓2 ─ bloque 2C ─ ↓2 ─ bloque 4C ─ ↓2 ─ bloque 8C     codificador
                                                          └ 1x1 → L      latente (H/8, W/8)
      1x1 → 8C ─ ↑2 ─ bloque 4C ─ ↑2 ─ bloque 2C ─ ↑2 ─ bloque C ─ 1x1   decodificador
    salida (1, H, W)

Decisiones de diseño (ver docs/decisions.md, D6):

* Sin conexiones de salto entre codificador y decodificador. Si las hubiera
  (como en U-Net), la información podría saltarse el cuello de botella y el
  modelo dejaría de ser un autoencoder: toda la reconstrucción debe pasar por
  la representación latente.
* Sin aprendizaje residual (predecir el ruido y restarlo de la entrada):
  sería otra conexión directa entrada→salida.
* Reducción de resolución con convoluciones de paso 2 (aprendibles) en lugar
  de max-pooling, para no descartar información de forma fija.
* Aumento de resolución con interpolación bilineal + convolución, en lugar de
  convoluciones transpuestas, que tienden a producir artefactos de tablero de
  ajedrez (Odena et al., 2016).
* Salida lineal, sin sigmoide: en fluorescencia muchos píxeles están cerca de
  0, y una sigmoide se saturaría ahí y frenaría el aprendizaje. La salida se
  recorta a [0, 1] solo al evaluar.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """Dos convoluciones 3x3, cada una con BatchNorm y ReLU.

    BatchNorm estabiliza el entrenamiento y permite tasas de aprendizaje más
    altas; dos convoluciones 3x3 seguidas cubren un campo receptivo de 5x5
    con menos parámetros que una sola convolución 5x5.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ConvDAE(nn.Module):
    """Autoencoder convolucional para eliminar ruido de imágenes de un canal."""

    def __init__(self, base_channels: int = 32, depth: int = 3, latent_channels: int = 32) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth debe ser al menos 1")
        self.depth = depth
        self.latent_channels = latent_channels
        channels = [base_channels * 2**i for i in range(depth + 1)]  # p. ej. [32, 64, 128, 256]

        # Codificador: extrae características y reduce la resolución.
        encoder: list[nn.Module] = [ConvBlock(1, channels[0])]
        for c_in, c_out in zip(channels[:-1], channels[1:], strict=True):
            encoder += [
                nn.Conv2d(c_in, c_in, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c_in),
                nn.ReLU(inplace=True),
                ConvBlock(c_in, c_out),
            ]
        self.encoder = nn.Sequential(*encoder)

        # Cuello de botella: proyección 1x1 a pocos canales (representación comprimida).
        self.to_latent = nn.Sequential(
            nn.Conv2d(channels[-1], latent_channels, 1), nn.ReLU(inplace=True)
        )
        self.from_latent = nn.Sequential(
            nn.Conv2d(latent_channels, channels[-1], 1), nn.ReLU(inplace=True)
        )

        # Decodificador: recupera la resolución a partir del código latente.
        decoder: list[nn.Module] = []
        for c_in, c_out in zip(channels[:0:-1], channels[-2::-1], strict=True):
            decoder += [
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ConvBlock(c_in, c_out),
            ]
        self.decoder = nn.Sequential(*decoder)
        self.head = nn.Conv2d(channels[0], 1, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Imagen ruidosa → código latente (L, H/2^depth, W/2^depth)."""
        return self.to_latent(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Código latente → imagen reconstruida."""
        return self.head(self.decoder(self.from_latent(z)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        factor = 2**self.depth
        if x.shape[-2] % factor or x.shape[-1] % factor:
            raise ValueError(f"Alto y ancho deben ser múltiplos de {factor}; entrada {x.shape}")
        return self.decode(self.encode(x))

    def compression_ratio(self) -> float:
        """Tamaño del código latente relativo a la entrada (valores latentes / píxeles).

        Con depth = 3 y L = 32: 32 / 4³ = 0.5, es decir, el código tiene la
        mitad de valores que la imagen. Junto con el criterio de denoising,
        esto impide que la red aprenda la función identidad.
        """
        return self.latent_channels / 4**self.depth


def count_parameters(model: nn.Module) -> int:
    """Número de parámetros entrenables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
