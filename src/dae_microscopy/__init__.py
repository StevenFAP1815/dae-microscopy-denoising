"""Denoising Autoencoder para imágenes de microscopía de fluorescencia.

Módulos:
    config     Configuración de experimentos y semillas.
    data       Descarga, división y carga del dataset FMD.
    noise      Modelos de ruido gaussiano y de Poisson.
    model      Arquitectura del DAE convolucional.
    train      Bucle de entrenamiento.
    evaluate   Métricas, baselines clásicos y evaluación.
    visualize  Figuras de resultados.
"""

__version__ = "0.1.0"
