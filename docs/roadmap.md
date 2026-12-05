# Hoja de ruta del proyecto

El proyecto avanza por **etapas** divididas en **subetapas**. Cada subetapa termina con un commit propio, de modo que el historial de Git refleja el avance paso a paso. Una subetapa se marca como completada solo cuando su criterio de aceptación se cumple.

**Entorno de ejecución:** el código vive en este repositorio. El entrenamiento y la evaluación se ejecutan en **Google Colab con GPU**: el notebook clona el repositorio, instala las dependencias, descarga los datos y guarda los resultados en Google Drive para que persistan entre sesiones. Las pruebas rápidas y los tests se pueden correr en local con CPU.

Convención de commits: `tipo(etapa): descripción`, por ejemplo `feat(data): división train/val/test por campo de visión`.

**Flujo de Git:** cada subetapa se desarrolla en una rama (`stage-N/nombre`) y se integra en `main` mediante un pull request con *squash*, de modo que en `main` queda un commit por subetapa. Desde la primera subetapa con tests, GitHub Actions ejecuta `pytest` en cada pull request.

---

## Etapa 0. Fundación del repositorio

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 0.1 | README, hoja de ruta, `.gitignore` y licencia | Repositorio público creado con el primer commit | ✅ |
| 0.2 | Registro de decisiones (`docs/decisions.md`) | Dataset, entorno, uso del hardware, ruido y modelo justificados | ✅ |
| 0.3 | Estructura del paquete, dependencias fijadas, configuración tipada e integración continua | El paquete se instala; CI ejecuta lint y tests en cada pull request | ✅ |
| 0.4 | Notebook de arranque en Colab | Clona el repositorio, instala y detecta la GPU | ⬜ |

## Etapa 1. Datos

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 1.1 | Descarga y verificación del dataset | Script reproducible; conteo de archivos y formato comprobados | ⬜ |
| 1.2 | Exploración de datos | Figura de muestras con rangos de intensidad y tamaños | ⬜ |
| 1.3 | División train/val/test por campo de visión | Ningún campo de visión aparece en dos conjuntos (con test) | ⬜ |
| 1.4 | Extracción de parches y `Dataset` de PyTorch | Lotes con la forma y el rango esperados (con test) | ⬜ |

## Etapa 2. Modelo de ruido

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 2.1 | Ruido gaussiano y de Poisson | Tests de rango, determinismo con semilla y estadística | ⬜ |
| 2.2 | Calibración de niveles | Tabla del PSNR de entrada por tipo y nivel; figura comparativa | ⬜ |

## Etapa 3. Modelo

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 3.1 | Arquitectura del DAE convolucional | Test: la salida tiene la misma forma que la entrada; número de parámetros reportado | ⬜ |
| 3.2 | Prueba de cordura: sobreajustar un lote | La pérdida sobre un lote tiende a cero | ⬜ |

## Etapa 4. Entrenamiento

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 4.1 | Bucle de entrenamiento con validación, registro y checkpoints | Las curvas de pérdida se guardan en CSV | ⬜ |
| 4.2 | Entrenamiento completo por tipo y nivel de ruido (Colab GPU) | Un modelo guardado por configuración | ⬜ |

## Etapa 5. Evaluación

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 5.1 | Métricas (PSNR, SSIM) y baselines clásicos (filtro gaussiano, mediana) | Tests de métricas sobre casos conocidos | ⬜ |
| 5.2 | Tabla de resultados en el conjunto de prueba | CSV con media ± desviación estándar | ⬜ |
| 5.3 | Generalización: entrenar con un ruido y evaluar con el otro, y con ruido real | Tabla cruzada | ⬜ |
| 5.4 | Análisis cualitativo: ejemplos, mapas de error y fallos | Figuras finales en `outputs/figures/` | ⬜ |

## Etapa 6. Comunicación de resultados

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 6.1 | Interpretación final en el notebook y el README | Sección de interpretación completa | ⬜ |
| 6.2 | Informe | Siete secciones; figuras generadas por el código | ⬜ |
| 6.3 | Presentación | Diez diapositivas como máximo, coherentes con el informe | ⬜ |
| 6.4 | Verificación final | El notebook corre de cero en un entorno de Colab nuevo | ⬜ |
