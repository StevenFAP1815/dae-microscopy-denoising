# Hoja de ruta del proyecto

El proyecto avanza por **etapas** divididas en **subetapas**. Cada subetapa termina con un commit propio, de modo que el historial de Git refleja el avance paso a paso. Una subetapa se marca como completada solo cuando su criterio de aceptación se cumple.

**Entorno de ejecución:** el código vive en este repositorio. El entrenamiento y la evaluación se ejecutan en **Google Colab con GPU**: el notebook clona el repositorio, instala el paquete, descarga los datos y guarda los resultados en Google Drive para que persistan entre sesiones. Los tests se ejecutan en local y en la integración continua.

Convención de commits: `tipo(ámbito): descripción`, por ejemplo `feat(data): división por campo de visión`.

**Flujo de Git:** cada subetapa se desarrolla en una rama (`stage-N/nombre`) y se integra en `main` mediante un pull request con *squash*, de modo que en `main` queda un commit por subetapa. La rama `main` está protegida: solo admite cambios por pull request y con la integración continua (ruff + pytest) en verde.

**Estados:** ✅ completada · 🟡 código listo y probado; pendiente de ejecución en Colab · ⬜ pendiente

---

## Etapa 0. Fundación del repositorio

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 0.1 | README, hoja de ruta, `.gitignore` y licencia | Repositorio público creado con el primer commit | ✅ |
| 0.2 | Registro de decisiones (`docs/decisions.md`) | Dataset, entorno, uso del hardware, ruido y modelo justificados | ✅ |
| 0.3 | Estructura del paquete, dependencias fijadas, configuración tipada e integración continua | El paquete se instala; CI ejecuta lint y tests en cada pull request | ✅ |
| 0.4 | Notebook de Colab, generado desde `scripts/build_notebook.py` | Clona el repositorio, instala el paquete y detecta la GPU | ✅ |

## Etapa 1. Datos

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 1.1 | Descarga y verificación del dataset | Script idempotente; 12 tipos × 20 campos con referencia y 50 capturas | ✅ |
| 1.2 | Exploración de datos | Figuras de muestras por tipo e histogramas de intensidad | ✅ |
| 1.3 | División por campo de visión: 18 de entrenamiento, el 20 de validación y el 19 de prueba (oficial) | Test: ningún campo de visión aparece en dos conjuntos | ✅ |
| 1.4 | Muestreo de parches en GPU con aumento de datos | Tests de forma, rango, reproducibilidad y recortes reales | ✅ |

## Etapa 2. Modelo de ruido

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 2.1 | Ruido gaussiano y de Poisson | Tests de media, varianza (Var = λ en Poisson), rango y reproducibilidad | ✅ |
| 2.2 | Calibración de niveles | Tabla del PSNR de entrada por condición; figura comparativa | ✅ |

## Etapa 3. Modelo

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 3.1 | Arquitectura del DAE convolucional | Tests: forma de salida, cuello de botella, flujo del gradiente | ✅ |
| 3.2 | Prueba de cordura: sobreajustar un lote | La pérdida sobre un lote fijo cae por debajo del 10 % de la inicial | ✅ |

## Etapa 4. Entrenamiento

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 4.1 | Bucle de entrenamiento: precisión mixta, validación, registro y checkpoints | Test de extremo a extremo; historial en CSV | ✅ |
| 4.2 | Entrenamiento completo por tipo y nivel de ruido (Colab GPU) | Un modelo guardado por condición | ✅ |

## Etapa 5. Evaluación

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 5.1 | Métricas (PSNR, SSIM), baselines ajustados en validación y latencia | Tests de métricas sobre casos conocidos | ✅ |
| 5.2 | Pipeline de evaluación y figuras | Test de integración del pipeline completo | ✅ |
| 5.3 | Ejecución de la evaluación: tabla principal, generalización y ruido real | CSV con media ± desviación estándar en `outputs/results/` | ✅ |
| 5.4 | Análisis cualitativo: ejemplos, mapas de error y fallos | Figuras finales en `outputs/figures/` | ✅ |
| 5.5 | Ablación: tamaño del cuello de botella, con razón de compresión 0,5 frente a 1,0 (D8) | Tabla y figura comparativas en `outputs/ablation_latent64/` | ✅ |

## Etapa 6. Comunicación de resultados

| # | Subetapa | Criterio de aceptación | Estado |
|---|---|---|---|
| 6.1 | Interpretación final en el notebook y el README | Sección de interpretación completa | ✅ |
| 6.2 | Informe (`report/build_report.js`) | Siete secciones; figuras y tablas generadas desde los resultados guardados | ✅ |
| 6.3 | Presentación (`presentation/build_presentation.js`) | Diecisiete diapositivas con la misma estructura de secciones que el informe, incluidos extractos de código, curvas de entrenamiento, métricas y ecuaciones del DAE | ✅ |
| 6.4 | Verificación final | El notebook corre de cero en un entorno de Colab nuevo; diferencias con la corrida original en `outputs/results/reproducibility_check.csv` | ✅ |
