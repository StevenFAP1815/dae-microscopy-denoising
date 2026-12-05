# Denoising Autoencoder para la restauración de imágenes de microscopía de fluorescencia

Restauración de imágenes de microscopía de fluorescencia degradadas por ruido de adquisición mediante un **autoencoder de eliminación de ruido** (*Denoising Autoencoder*, DAE) convolucional.

## Motivación

En microscopía de fluorescencia, aumentar la intensidad de la luz o el tiempo de exposición mejora la señal, pero daña la muestra (fotoblanqueo y fototoxicidad). Si se adquiere con poca luz, aparece ruido que dificulta contar y segmentar estructuras celulares. Un DAE aprende a reconstruir la imagen limpia a partir de una versión degradada y, para lograrlo, aprende la estructura típica de los datos en lugar de copiar la entrada (Vincent et al., 2008).

## Alcance

- DAE convolucional con cuello de botella, entrenado con error cuadrático medio (MSE).
- Dos modelos de ruido con base física: **Poisson** (conteo de fotones) y **gaussiano** (ruido de lectura del sensor), con tres niveles cada uno.
- Evaluación cuantitativa (PSNR, SSIM) y cualitativa (ejemplos y mapas de error).
- Comparación con métodos clásicos: filtro gaussiano y filtro de mediana.
- Experimento de generalización entre tipos de ruido.

## Estado del proyecto

El avance por etapas está en [`docs/roadmap.md`](docs/roadmap.md).

## Estructura del repositorio

```
├── docs/          # hoja de ruta y registro de decisiones
├── configs/       # configuración de experimentos (etapa 0.3)
├── src/           # código fuente modular (etapa 0.3)
├── notebooks/     # notebook principal para Google Colab
├── tests/         # pruebas automatizadas
└── outputs/       # figuras y tablas generadas (no versionadas)
```

## Reproducción

Las instrucciones para ejecutar el proyecto en Google Colab se añadirán en la etapa 0.4.

## Licencia

El código se distribuye bajo la licencia MIT (ver [`LICENSE`](LICENSE)). Los datos pertenecen a sus autores y se usan según sus propios términos; las citas correspondientes figuran en el registro de decisiones.
