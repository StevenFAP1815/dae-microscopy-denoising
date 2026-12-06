# Registro de decisiones

Cada decisión técnica que no es obvia se documenta aquí con su contexto, la opción elegida, las alternativas descartadas y el motivo. Formato inspirado en los *Architecture Decision Records* (ADR).

---

## D1. Dataset principal: Fluorescence Microscopy Denoising (FMD)

**Contexto.** Hace falta un conjunto de imágenes de microscopía de fluorescencia con referencias limpias. Debe ser público, estar bien documentado y ser lo bastante variado como para evaluar la generalización.

**Decisión.** Usar el dataset FMD (Zhang et al., 2019).

**Motivos.**
- Contiene 12 000 imágenes reales adquiridas con microscopios confocal, de dos fotones y de campo amplio, con muestras biológicas variadas: células, pez cebra y tejido cerebral de ratón.
- La referencia limpia de cada campo de visión se estima promediando 50 capturas. Las capturas individuales contienen ruido Poisson-gaussiano real del instrumento.
- Permite dos tipos de evaluación complementarios: **controlada**, con ruido sintético añadido a las referencias limpias, y **realista**, con capturas ruidosas reales que el modelo no ha visto.
- El artículo original compara diez métodos de eliminación de ruido, lo que sirve de contexto para los resultados.

**Alternativas descartadas.**
- *BBBC039* (Broad Bioimage Benchmark Collection): licencia CC0, 200 campos de visión y máscaras de núcleos, pero sin capturas ruidosas reales. **Se mantiene como respaldo** si la descarga de FMD falla.
- *`skimage.data.cells3d`*: un único volumen. Los cortes contiguos están correlacionados y eso limita una división independiente.
- *MNIST*: no es microscopía.
- *W2S*: está orientado a superresolución conjunta, no solo a eliminar ruido.

**Consideraciones.**
- El repositorio de código de FMD tiene licencia MIT. Los datos no indican una licencia explícita, por lo que se usan con fines académicos y citando el artículo.
- Las 12 000 imágenes no son 12 000 muestras independientes: son repeticiones de un número menor de campos de visión. La división se hace **por campo de visión** (ver D4).

**Citas.**
- Zhang, Y., Zhu, Y., Nichols, E., Wang, Q., Zhang, S., Smith, C. y Howard, S. (2019). A Poisson-Gaussian denoising dataset with real fluorescence microscopy images. En *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 11710–11718).
- Respaldo: Caicedo, J. C. et al. (2019). Evaluation of deep learning strategies for nucleus segmentation in fluorescence images. *Cytometry Part A*. Ljosa, V., Sokolnicki, K. L. y Carpenter, A. E. (2012). Annotated high-throughput microscopy image sets for validation. *Nature Methods*, 9(7), 637. https://doi.org/10.1038/nmeth.2083

*Pendiente de verificar en la subetapa 1.1: número exacto de configuraciones y campos de visión, resolución, formato, tamaño de la descarga y división oficial de prueba.*

---

## D2. Entorno de ejecución: Google Colab con GPU y desarrollo local

**Contexto.** El equipo local no tiene una GPU compatible con CUDA (Intel Iris Xe, CPU de 4 núcleos y 12 GB de RAM).

**Decisión.**
- El **entrenamiento y la evaluación** se ejecutan en Google Colab con GPU.
- El **desarrollo, los tests y las pruebas rápidas** se hacen en local con CPU, en un entorno virtual de Python 3.13.
- El código vive en este repositorio y el notebook de Colab lo clona en cada sesión.

**Motivos.** La GPU acelera el entrenamiento convolucional en uno o dos órdenes de magnitud. Mantener el código en módulos `.py` versionados, y no dentro del notebook, permite testearlo en local y garantiza que Colab ejecute siempre la versión registrada en Git.

**Consecuencias.**
- La sesión de Colab es temporal: su disco se borra al desconectarse. Los checkpoints y resultados se guardan en Google Drive.
- La versión de PyTorch preinstalada en Colab **no se reinstala**. Reinstalarla descargaría unos 2 GB en cada sesión. En su lugar, cada ejecución registra las versiones reales (Python, PyTorch, CUDA, GPU) en un archivo de resultados para que el experimento se pueda reproducir.

---

## D3. Uso eficiente del hardware

**Contexto.** En el entrenamiento de redes, el cuello de botella no siempre es la GPU. Muchas veces es la **entrada y salida de datos**: la latencia de lectura y el ancho de banda del disco o de la red, y la transferencia de CPU a GPU. Una GPU que espera datos está desperdiciada.

**Decisiones.**
1. **Datos en el disco local de Colab, no en Drive.** Google Drive montado en Colab funciona por red, con alta latencia en cada archivo. El dataset se descarga y se descomprime en el disco local de la sesión (`/content`). Drive solo se usa para guardar resultados.
2. **Precarga en memoria.** Las imágenes de referencia se leen una sola vez y se guardan en arrays de NumPy. Así cada época evita miles de lecturas de archivos pequeños.
3. **Ruido generado en la GPU y en cada lote.** El ruido sintético se crea sobre la marcha con operaciones de PyTorch en la GPU. Con eso se evita que la CPU, que en Colab tiene solo 2 núcleos, sea el cuello de botella, y además cada época recibe ruido nuevo, que funciona como aumento de datos. En validación y prueba el ruido se genera con una semilla fija para que la comparación sea justa.
4. **Transferencia eficiente CPU→GPU.** Se usa `pin_memory=True` en el `DataLoader` (memoria bloqueada en RAM, que la GPU puede copiar más rápido) y `non_blocking=True` en `.to(device)`, para que la copia se solape con el cómputo.
5. **Precisión mixta automática (AMP).** `torch.autocast` con `float16` en la GPU reduce a la mitad la memoria y el ancho de banda de las activaciones, y aprovecha los Tensor Cores. `GradScaler` evita que los gradientes pequeños se pierdan por *underflow* (valores demasiado pequeños para float16).
6. **Tamaño de lote ajustado a la memoria de la GPU**, medido y no adivinado, para maximizar el rendimiento sin errores de falta de memoria.
7. **Checkpoints cada N épocas, no en cada época.** Escribir en Drive es lento y bloquea el entrenamiento.
8. **Medición explícita.** Se registran el rendimiento de entrenamiento (parches por segundo) y la **latencia de inferencia** (milisegundos por imagen) en GPU y CPU. Ese dato es relevante en la práctica: indica si el método se puede usar durante la adquisición en el microscopio.

**Compromiso aceptado.** `torch.backends.cudnn.benchmark=True` acelera las convoluciones, pero introduce no determinismo. Para el entrenamiento se prioriza la velocidad: las semillas fijan los datos, la inicialización y el ruido, pero pueden existir diferencias numéricas mínimas entre ejecuciones en la GPU. Esto se documenta como limitación.

---

## D4. División de los datos por campo de visión

**Decisión.** Dividir los datos en entrenamiento, validación y prueba por **campo de visión**, nunca por imagen ni por parche. Si FMD define un conjunto de prueba oficial, se respeta para que los resultados se puedan comparar con la literatura.

**Motivo.** Las capturas y los parches de un mismo campo de visión son casi idénticos. Repartirlos entre conjuntos produciría una **fuga de datos**, con métricas infladas que no reflejan la generalización real (Kapoor y Narayanan, 2023).

---

## D5. Modelos de ruido y niveles

**Contexto.** En microscopía de fluorescencia el ruido tiene dos componentes físicas principales:
- **Ruido de disparo (Poisson):** procede del conteo de fotones y su varianza es igual a la señal. Domina cuando hay poca luz.
- **Ruido de lectura (gaussiano):** procede de la electrónica del sensor y no depende de la señal.

**Decisión.** Con las imágenes normalizadas a [0, 1]:

| Tipo | Leve | Medio | Severo |
|---|---|---|---|
| Gaussiano (desviación σ) | 0.05 | 0.10 | 0.20 |
| Poisson (fotones en el máximo, *peak*) | 50 | 20 | 5 |

En el caso de Poisson, la imagen ruidosa se obtiene como `Poisson(imagen × peak) / peak`: menos fotones implican más ruido relativo.

**Calibración (subetapa 2.2).** Se mide el PSNR de las imágenes ruidosas en cada nivel. Si los rangos de los dos tipos no son comparables, se ajustan los niveles para que la comparación entre tipos de ruido sea justa, y el ajuste queda registrado aquí.

---

## D6. Modelo y función de pérdida

**Decisión.** DAE convolucional (codificador → cuello de botella → decodificador) entrenado con el error cuadrático medio (MSE).

**Motivos.** Es la técnica objeto del proyecto (Vincent et al., 2008, 2010). Las convoluciones aprovechan la estructura local y la invariancia a la traslación de las imágenes. El MSE es la pérdida estándar de la reconstrucción, y minimizarlo equivale a maximizar el PSNR.

**Limitación conocida.** El MSE tiende a producir salidas suavizadas porque predice la media de las reconstrucciones posibles. Se analiza con mapas de error.

**Se excluyen expresamente** las arquitecturas con conexiones de salto entre codificador y decodificador (U-Net), las GAN y los modelos preentrenados. Las conexiones de salto dejarían pasar la entrada sin pasar por el cuello de botella, y entonces el modelo ya no sería un autoencoder.

---

## D7. Prácticas de ingeniería

- **Git:** una rama por subetapa, integrada en `main` mediante un pull request con *squash*. Así cada subetapa queda como un único commit descriptivo en `main`.
- **Integración continua:** GitHub Actions ejecuta los tests en cada push y pull request desde que existe el primer test.
- **Commits** con el correo *noreply* de GitHub, para no exponer datos personales en un repositorio público.
- **Reproducibilidad:** semillas fijas, configuración centralizada, dependencias fijadas y registro de las versiones del entorno en cada ejecución.

---

## D8. Ablación: tamaño del cuello de botella

**Contexto.** En la evaluación (subetapa 5.3), el PSNR del DAE se estanca en unos 34,5 dB aunque la entrada mejore: con el ruido real más débil (promedio de 16 capturas) la salida queda por debajo de la propia entrada (34,5 frente a 39,4 dB). Los mapas de error (subetapa 5.4) muestran que el error se concentra en la textura fina del interior de los núcleos. La hipótesis es que el cuello de botella, con razón de compresión 0,5, descarta ese detalle.

**Decisión.** Repetir el entrenamiento y la evaluación completos cambiando **un único factor**: `latent_channels` pasa de 32 a 64, es decir, la razón de compresión pasa de 0,5 a 1,0 (`configs/ablation_latent64.yaml`). El resto de la configuración, las semillas y la división de los datos no cambian, de modo que cualquier diferencia se atribuye al tamaño del cuello de botella.

**Por qué 64 y no más.** Con una razón de compresión mayor que 1, el código latente tendría más valores que la imagen y el modelo dejaría de ser un autoencoder con cuello de botella (subcompleto), que es el objeto del proyecto (D6). 1,0 es el máximo que conserva esa condición.

**Cómo se interpreta.** Si el techo sube, se confirma que la compresión limita la fidelidad. Si no sube, se descarta la hipótesis y la causa hay que buscarla en otra parte, por ejemplo en la duración del entrenamiento o en la pérdida MSE.

**Resultado (subetapa 5.5).** La hipótesis **no se confirma**. Con razón de compresión 1,0, el DAE queda entre 0,1 y 0,5 dB *por debajo* del modelo de razón 0,5 en las 11 condiciones (6 sintéticas y 5 reales), y su techo con ruido real baja de 34,5 a 34,0 dB. Las diferencias son pequeñas frente a la variabilidad entre imágenes (desviación de unos 2 dB) y proceden de una sola semilla, así que no se interpretan como una mejora del modelo estrecho, sino como **ausencia de efecto**. El número de canales del cuello de botella no es lo que limita la fidelidad.

**Explicaciones alternativas, compatibles con los datos y no probadas aquí:**

1. **La reducción espacial.** Con `depth` 3, el código latente tiene 1/8 de la resolución por lado. Reconstruir el detalle fino exige que el decodificador lo "invente" con interpolación bilineal y convoluciones, sin importar cuántos canales tenga el código.
2. **La pérdida MSE**, que favorece salidas suavizadas (D6).
3. **Un entrenamiento corto.** El PSNR de validación seguía subiendo entre los pasos 3000 y 4000 (de 0,07 a 0,66 dB, según la condición), aunque la tasa de aprendizaje con decaimiento coseno ya estaba llegando a cero.

---

## Referencias del registro

- Kapoor, S. y Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
- Vincent, P., Larochelle, H., Bengio, Y. y Manzagol, P.-A. (2008). Extracting and composing robust features with denoising autoencoders. En *Proceedings of the 25th International Conference on Machine Learning* (pp. 1096–1103).
- Vincent, P., Larochelle, H., Lajoie, I., Bengio, Y. y Manzagol, P.-A. (2010). Stacked denoising autoencoders. *Journal of Machine Learning Research*, 11, 3371–3408.

*Antes de incluir estas referencias en el informe, se verifican los datos bibliográficos (páginas, volumen y DOI).*
