# Denoising Autoencoder para la restauración de imágenes de microscopía de fluorescencia

[![CI](https://github.com/StevenFAP1815/dae-microscopy-denoising/actions/workflows/ci.yml/badge.svg)](https://github.com/StevenFAP1815/dae-microscopy-denoising/actions/workflows/ci.yml)
[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/StevenFAP1815/dae-microscopy-denoising/blob/main/notebooks/dae_microscopy_colab.ipynb)

Este proyecto restaura imágenes de microscopía de fluorescencia degradadas por ruido de adquisición con un **autoencoder de eliminación de ruido** (*Denoising Autoencoder*, DAE) convolucional entrenado desde cero.

## Motivación

En microscopía de fluorescencia, subir la intensidad de la luz o el tiempo de exposición mejora la señal, pero daña la muestra (fotoblanqueo y fototoxicidad). Si se adquiere con poca luz, aparece ruido que dificulta contar y segmentar estructuras celulares. Un DAE aprende a reconstruir la imagen limpia a partir de una versión degradada y, al hacerlo, aprende la estructura típica de los datos en lugar de copiar la entrada (Vincent et al., 2008).

## Alcance

- DAE convolucional con cuello de botella, entrenado con error cuadrático medio (MSE).
- Dos modelos de ruido con base física: **Poisson** (conteo de fotones) y **gaussiano** (ruido de lectura del sensor), con tres niveles cada uno.
- Evaluación cuantitativa (PSNR, SSIM) y cualitativa (ejemplos y mapas de error).
- Comparación con métodos clásicos: filtro gaussiano y filtro de mediana.
- Generalización entre tipos de ruido y validación externa con **ruido real** de microscopio.
- Medición de la latencia de inferencia en GPU y CPU.

## Datos

Se usa el dataset *Fluorescence Microscopy Denoising* (FMD; Zhang et al., 2019): 12 configuraciones de microscopio (confocal, dos fotones y campo amplio) y de muestra, con 20 campos de visión y 50 capturas por campo. La referencia limpia de cada campo es el promedio de sus 50 capturas. Los datos no se incluyen en el repositorio; se descargan con el propio código.

## Estructura del repositorio

```
├── configs/default.yaml        # todos los hiperparámetros del experimento
├── docs/
│   ├── roadmap.md              # etapas y subetapas del proyecto
│   └── decisions.md            # registro de decisiones técnicas justificadas
├── notebooks/
│   └── dae_microscopy_colab.ipynb  # notebook principal (Google Colab)
├── scripts/build_notebook.py   # genera el notebook a partir de código revisable
├── src/dae_microscopy/
│   ├── config.py               # configuración tipada, semillas, entorno
│   ├── data.py                 # descarga, verificación, división y parches en GPU
│   ├── noise.py                # ruido gaussiano y de Poisson
│   ├── model.py                # arquitectura del DAE
│   ├── train.py                # bucle de entrenamiento (AMP, checkpoints, registro)
│   ├── evaluate.py             # métricas, baselines y latencia
│   ├── visualize.py            # figuras
│   └── pipeline.py             # orquestación de extremo a extremo
├── tests/                      # pruebas automatizadas (pytest)
└── outputs/                    # tablas y figuras generadas
```

## Reproducción

### En Google Colab (recomendado, con GPU)

1. Abrir el notebook con el botón **Abrir en Colab**.
2. Seleccionar *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU*.
3. Ejecutar todas las celdas. Los modelos y resultados se guardan en `MyDrive/dae-microscopy/`. Si la sesión se desconecta, al volver a ejecutar se retoma sin reentrenar.

### En local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest                                                # tests
python -m dae_microscopy.pipeline --config configs/default.yaml --stage all
```

Sin GPU, el entrenamiento completo es lento: en local se recomienda usar solo los tests.

## Licencia

El código se distribuye bajo la licencia MIT (ver [`LICENSE`](LICENSE)). Los datos pertenecen a sus autores y se usan según sus propios términos; las citas correspondientes figuran en [`docs/decisions.md`](docs/decisions.md).
