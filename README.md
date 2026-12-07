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

## Resultados principales

Las cifras son del campo de visión de prueba (12 imágenes de 512 × 512, una por configuración) y se obtuvieron en una GPU Tesla T4. Las tablas completas están en [`outputs/results/`](outputs/results/) y las figuras, en [`outputs/figures/`](outputs/figures/).

| PSNR medio (dB) | Entrada ruidosa | Mejor filtro clásico | DAE |
|---|---|---|---|
| Gaussiano, σ = 0,05 | 26,8 | 34,8 | 34,8 |
| Gaussiano, σ = 0,20 | 16,2 | 30,2 | **32,0** |
| Poisson, peak = 50 | 27,1 | **35,2** | 34,6 |
| Poisson, peak = 5 | 17,3 | 30,9 | **32,1** |
| Ruido real, captura cruda | 27,0 | **33,0** | 32,5 |
| Ruido real, promedio de 16 capturas | 39,4 | **40,8** | 34,5 |

**Interpretación:**

1. **El DAE aporta más cuanto peor es la señal.** Con ruido sintético fuerte supera al mejor filtro clásico ajustado por 1,2 a 1,9 dB de PSNR y por 0,03 a 0,08 de SSIM. Con ruido débil, empata o pierde por poco.
2. **Su calidad tiene un techo de unos 34,5 dB.** Por mucho que mejore la entrada, la salida no lo supera: con el ruido real más débil (promedio de 16 capturas), el DAE deja la imagen peor que la entrada sin procesar. Los mapas de error muestran que la red elimina el ruido del fondo, pero suaviza la textura fina del interior de los núcleos.
3. **El techo no se debe al número de canales del cuello de botella.** En la ablación se duplicaron (razón de compresión de 0,5 a 1,0) y el resultado no mejoró: varió entre −0,1 y −0,5 dB en las 11 condiciones. Las explicaciones que siguen abiertas son la reducción de la resolución espacial (factor 8 por lado), la tendencia del MSE a suavizar y un entrenamiento corto ([`docs/decisions.md`](docs/decisions.md), D8).
4. **Entrenar con ruido fuerte generaliza mejor.** El modelo entrenado con σ = 0,20 mantiene entre 31,3 y 32,2 dB en las seis condiciones; los entrenados con poco ruido caen hasta unos 28 dB cuando el ruido es fuerte.
5. **Con ruido real, el DAE entrenado solo con ruido simulado no supera en PSNR a un filtro gaussiano ajustado con datos reales.** Con la captura cruda, sí obtiene un SSIM mayor (0,846 frente a 0,825).
6. **Es viable para procesar en lote:** tarda 19,7 ms por imagen de 512 × 512 en GPU y 1,3 s en CPU.

**Uso recomendado:** como paso de limpieza para imágenes con poca luz (PSNR de entrada inferior a unos 30 dB). Con imágenes de buena calidad conviene no aplicarlo, porque suaviza detalle real.

## Estructura del repositorio

```
├── configs/default.yaml        # todos los hiperparámetros del experimento
├── configs/ablation_latent64.yaml  # ablación: cuello de botella con razón 1,0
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
├── report/                     # informe: build_report.js genera el .docx (y de él, el .pdf)
├── presentation/               # diapositivas: build_presentation.js genera el HTML autocontenido
└── outputs/                    # tablas y figuras generadas
```

## Reproducción

### En Google Colab (recomendado, con GPU)

1. Abrir el notebook con el botón **Abrir en Colab**.
2. Seleccionar *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU*.
3. Ejecutar todas las celdas. Los modelos y resultados se guardan en `MyDrive/dae-microscopy/`. Si la sesión se desconecta, al volver a ejecutar se retoma sin reentrenar.

#### Si la descarga de FMD falla

Los archivos de FMD están en el Google Drive de sus autores. Drive limita las descargas anónimas de archivos muy solicitados y, cuando se supera esa cuota, `gdown` falla con un mensaje de acceso denegado («too many users have viewed or downloaded this file»). No es un error del código ni de la cuenta, y suele resolverse solo en unas horas. Si hay que avanzar antes:

1. Abrir en el navegador el enlace de cada `.tar` que falte (`https://drive.google.com/file/d/<ID>`; los identificadores están en `FMD_GDRIVE_IDS`, en [`src/dae_microscopy/data.py`](src/dae_microscopy/data.py)) y guardarlo en `MyDrive/FMD_tars/`, con **Hacer una copia** o, si esa opción no aparece, descargándolo y subiéndolo a Drive. Una copia en la propia cuenta no está sujeta a la cuota del archivo original.
2. En el notebook, en lugar de la celda de descarga, extraer las copias al disco local:

   ```python
   from pathlib import Path
   from dae_microscopy.data import _safe_extract

   for tar_path in sorted(Path("/content/drive/MyDrive/FMD_tars").glob("*.tar")):
       if not (Path(config.data.root) / tar_path.stem).is_dir():
           _safe_extract(tar_path, Path(config.data.root))
   ```

3. Ejecutar la celda de verificación (`verify_dataset`), que confirma que no falta ninguna imagen.

### Verificación de la reproducibilidad

El notebook se volvió a ejecutar de principio a fin en una cuenta de Colab nueva (GPU Tesla T4, mismas versiones de librerías), sin reutilizar modelos ni datos. La comparación completa entre ambas corridas está en [`outputs/results/reproducibility_check.csv`](outputs/results/reproducibility_check.csv), generada con [`scripts/compare_runs.py`](scripts/compare_runs.py). Las cifras de este README, del informe y de la presentación son las de la corrida original.

| Qué se compara | Diferencia máxima entre corridas |
|---|---|
| Entrada ruidosa, filtros clásicos y calibración del ruido | 0 (resultados idénticos) |
| Cada DAE en su propia condición de entrenamiento (tabla principal) | 0,07 dB de PSNR; 0,002 de SSIM |
| Mejor DAE en cada nivel de ruido real | 0,23 dB de PSNR; 0,002 de SSIM |
| Cada DAE en otra condición: otro ruido simulado o ruido real (matrices) | 0,74 dB de PSNR; 0,03 de SSIM |

Las partes deterministas (generación del ruido con semilla fija, división de los datos y filtros) coinciden exactamente. El DAE varía porque el entrenamiento en GPU con precisión mixta no es determinista: el orden de algunas sumas en paralelo cambia entre ejecuciones, y el modelo final es ligeramente distinto.

La variación es mínima en la condición para la que se entrenó cada modelo y mayor fuera de ella. Las diferencias más grandes, de 0,4 a 0,7 dB, aparecen en dos casos: el modelo de Poisson peak = 5 evaluado con ruido distinto del suyo, y los modelos entrenados con ruido débil evaluados con gaussiano σ = 0,20. Es decir, el desempeño dentro de la distribución de entrenamiento es estable, pero el comportamiento fuera de ella depende en parte del azar del entrenamiento. Por eso, en las matrices de generalización conviene interpretar las tendencias, no diferencias de pocas décimas.

Las conclusiones no cambian. El filtro gaussiano sigue superando en PSNR a los seis DAE con ruido real, y los modelos entrenados con ruido simulado débil siguen siendo los mejores con ruido real. Con la captura cruda, el modelo con mejor PSNR pasa del entrenado con gaussiano σ = 0,10 al de σ = 0,05, que en ambas corridas quedan a menos de 0,3 dB entre sí. La latencia en CPU sí cambia entre sesiones (1,3 s frente a 0,95 s), porque depende del procesador que asigne Colab.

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
