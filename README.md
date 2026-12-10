# Clasificador de residuos reciclables

Proyecto de clasificación de imágenes con aprendizaje profundo para identificar tres categorías: **botella de plástico**, **lata metálica** y **cartón**. Se utiliza transferencia de aprendizaje con MobileNetV2 y TensorFlow.

## Objetivo
Desarrollar un clasificador que reciba una imagen y prediga a cuál de las tres categorías de residuos pertenece.

## Dataset y atribuciones
El notebook descarga imágenes desde Wikimedia Commons mediante su API. Por cada imagen registra en `creditos_dataset.csv` la página fuente, autor y licencia disponibles. Los datos pueden variar entre ejecuciones; revisa el CSV antes de redistribuir las imágenes y respeta las condiciones de cada licencia.

## Metodología
1. Búsqueda y descarga de imágenes para las tres clases.
2. Normalización de imágenes a JPEG y eliminación de duplicados exactos por SHA-256.
3. División de entrenamiento (80 %) y validación (20 %) con semilla fija.
4. Entrenamiento de una cabeza clasificadora sobre MobileNetV2 preentrenada en ImageNet.
5. Evaluación con exactitud, reporte de clasificación y matriz de confusión.
6. Prueba opcional con imágenes nuevas cargadas en Colab.

## Ejecutar
Abre [el notebook](Clasificador_Residuos_Reciclables.ipynb) directamente en [Google Colab](https://colab.research.google.com/github/miriamberenicee/clasificador-residuos-reciclables/blob/main/Clasificador_Residuos_Reciclables.ipynb) y usa **Entorno de ejecución → Ejecutar todas**. Se recomienda habilitar GPU. La primera ejecución requiere Internet para descargar imágenes y pesos preentrenados. La prueba de clasificación usa automáticamente imágenes reservadas de validación, por lo que no se detiene pidiendo subir archivos.

También se puede ejecutar el entrenamiento completo desde **GitHub → Actions → Entrenar y publicar clasificador de residuos → Run workflow**. Al finalizar, el flujo publica el modelo, las métricas, las gráficas, los créditos y el conjunto de datos en la carpeta `evidencias/`.

## Archivos generados
- `clasificador_residuos.keras`: modelo entrenado.
- `creditos_dataset.csv`: créditos y licencias de imágenes.
- `metricas.json`: métricas reales de la ejecución.
- `grafica_entrenamiento.png` y `matriz_confusion.png`: visualizaciones.
- `resultados_clasificador_residuos.zip`: paquete con resultados y dataset.
- `predicciones_prueba_externa.json` y `creditos_prueba_externa.csv`: resultados y atribuciones de las cinco imágenes independientes.
- `prueba_externa_5_imagenes.png`: evidencia visual de las cinco predicciones.

La referencia de cada imagen de prueba se asigna por la consulta usada en Wikimedia Commons; debe revisarse visualmente y no se considera una etiqueta humana verificada.

## Limitaciones
El desempeño depende de la variedad, calidad y etiquetado del dataset descargado. La exactitud de validación no garantiza el mismo resultado en fotografías del entorno real. La prueba con cinco imágenes es ilustrativa y no sustituye un conjunto de prueba independiente amplio. El proyecto es una demostración académica, no un sistema industrial.
