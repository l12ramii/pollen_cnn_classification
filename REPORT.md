# Informe Técnico: Clasificación de Polen mediante Redes Neuronales Convolucionales (CNN)

## 1. Introducción
El presente informe documenta el desarrollo de un modelo de aprendizaje profundo diseñado para clasificar un conjunto de datos de 30,000 imágenes de polen distribuidas en 15 clases. El estudio se divide en siete fases experimentales donde se ajustaron la arquitectura y los hiperparámetros básicos.

## 2. Metodología y Evolución del Modelo

### Fase I: Arquitectura Base y Sesgo de Predicción (Intentos 1-2)
El modelo inicial consistió en 3 bloques convolucionales con activación ReLU y `padding='same'`. 

![Primer Intento - Curvas de Aprendizaje](intento01.png)

* **Observación**: Aunque alcanzó un pico del 75% de accuracy en la época 8, el rendimiento colapsó al final del entrenamiento.
* **Análisis de Predicciones**: Al evaluar el modelo, se detectó un sesgo extremo, prediciendo casi exclusivamente las clases *Populus* y *Poaceae*.

![Matriz/Predicciones Iniciales](predicciones01.png)

* **Ajuste de Regularización**: Se intentó corregir aumentando el Dropout a 0.6 y el número de épocas, resultando en una gráfica de "dientes de sierra", síntoma de una alta inestabilidad por una tasa de aprendizaje (Learning Rate) desajustada para ese nivel de penalización.

![Segundo Intento - Inestabilidad](intento02.png)

### Fase II: Optimización de Hiperparámetros y Modelo Óptimo (Intentos 3-4)
Se redujo el Learning Rate a 0.0001 y se ajustó el Dropout a 0.45 para buscar una convergencia más suave.

![Tercer Intento - Estabilización](intento03.png)

* **Análisis del Tercer Intento**: La curva de validación se estabilizó por encima del 80%, confirmando que una tasa de aprendizaje menor es crucial para este dataset.
* **Modelo Final Seleccionado**: En el cuarto intento, al ampliar a 15 épocas, se identificó el límite de generalización del modelo. Aunque aparecieron latigazos en la accuracy de validación al final, este punto representó el mejor equilibrio entre aprendizaje y error.

![Cuarto Intento - Modelo Seleccionado](intento04.png)

## 3. Experimentación con Data Augmentation (Intentos 5-6)
Se introdujeron capas de `RandomFlip`, `RandomRotation` y `RandomZoom` para forzar a la red a aprender rasgos geométricos más robustos.

![Quinto Intento - Aumento Agresivo](intento05.png)

* **Resultado**: La precisión disminuyó drásticamente. Un aumento de datos demasiado agresivo (0.2) desvirtuó las características morfológicas necesarias para identificar las especies de polen. Se intentó suavizar el aumento y añadir traslación en el sexto intento, sin lograr recuperar los niveles del modelo óptimo.

![Sexto Intento - Aumento Suave](intento06.png)

## 4. Modificación de Arquitectura Final (Intento 7)
Como último recurso, se añadió una cuarta capa de convolución y se sustituyó la capa `Flatten` por `GlobalAveragePooling2D` para reducir el número de parámetros y mitigar el sobreajuste.

![Intento Final - Cambio de Arquitectura](intento07.png)

* **Conclusión Arquitectónica**: A pesar de ser una estructura teóricamente más avanzada, la inestabilidad en la validación persistió, confirmando que la configuración del **Intento 4** es la más fiable para los requisitos de este proyecto.

## 5. Predicciones finales
![predicciones_finales](predicciones02.png)

Se realizó la carga del modelo correspondiente al Intento 4 para ejecutar la fase de testeo sobre imágenes no vistas durante el entrenamiento. <br> Conclusiones de la validación visual:

* Corrección de Sesgo: El modelo demuestra una clasificación diversa, superando la tendencia de las primeras versiones de predecir únicamente las clases mayoritarias.
* Capacidad de Generalización: La variedad en las etiquetas asignadas confirma que la red identifica rasgos morfológicos específicos en lugar de memorizar patrones globales.
* Robustez: Las predicciones son consistentes con la morfología visual del polen, validando la estabilidad alcanzada con el learning rate de $10^{-4}$.Este resultado confirma que el modelo es estadísticamente fiable y funcional para la clasificación automatizada.

## 6. Conclusión
El éxito en la clasificación de polen depende de un control estricto de la tasa de aprendizaje ($10^{-4}$) y una regularización moderada (Dropout 0.45). El modelo seleccionado ofrece una base sólida con una precisión de validación superior al 80%, siendo la referencia para futuras implementaciones.
