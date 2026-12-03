# Clasificación de carreteras rectas y curvas

Comparación de siete estrategias de aprendizaje profundo para clasificar la geometría aparente de una carretera como **recta** o **curva**, utilizando imágenes de TuSimple. Se estudian ResNet18, MobileNetV2 y CLIP ViT-B/32 mediante extracción de características, Zero-Shot, Linear Probe y Fine-Tuning.

El proyecto acompaña el estudio **«Estudio Comparativo de Estrategias de Aprendizaje Profundo Basadas en CNN, Transformers y Modelos Fundacionales para la Clasificación Vial»**, de Pilar Sarahi Sánchez Ortiz y Ángel Jesús Banda Arias, Facultad de Ingeniería, Universidad Autónoma de Querétaro. El PDF se encuentra en `documents/`.

La tarea es clasificación de imágenes completas: las etiquetas indican la geometría visual predominante de la vía; no representan una estimación física de curvatura ni una segmentación de carriles.

## Contenido del proyecto

```text
ClasificacionCarriles/
├── data/processed/recta_curva/
│   ├── train/{recta,curva}/       # Imágenes y JSON de anotación
│   ├── test/{recta,curva}/
│   └── metadata/                # Historial de etiquetas y manifiesto
├── documents/                  # Artículo del proyecto
├── notebooks/                  # Preparación, experimentos y análisis
└── results/
    ├── figures/                # Gráficas de datos, validación y prueba
    ├── metrics/                # Manifiestos, búsquedas y métricas finales
    └── predictions/evaluacion_final/
```

La copia del proyecto incluye el subconjunto etiquetado y los resultados de referencia. Los datos originales completos de TuSimple en `data/raw/tusimple/` se descargan únicamente si se ejecuta la etapa de etiquetado. Las notebooks de experimentación no guardan pesos entrenados ni checkpoints; una nueva evaluación desde cero requiere volver a ajustar los modelos.

## Datos utilizados

Se incluyen 477 imágenes RGB de 1280 × 720 píxeles, con esta distribución comprobada en las carpetas y los manifiestos:

| Partición | Recta | Curva | Total |
|---|---:|---:|---:|
| Desarrollo (`train`) | 236 | 147 | 383 |
| Prueba reservada (`test`) | 58 | 36 | 94 |
| Total | 294 | 183 | 477 |

Cada imagen tiene un JSON asociado que conserva, entre otros datos, la etiqueta, el split y el origen `raw_file` de TuSimple. Es necesario copiar los JSON junto con las imágenes: sirven para validar el dataset y reconstruir los grupos por secuencia. La carpeta `metadata/` conserva `etiquetas_continuas.json` y `manifiesto_etiquetado_continuo.csv`.

Para reproducir el estudio, utiliza este subconjunto sin cambiar etiquetas, nombres, metadatos ni particiones. Etiquetar imágenes nuevamente reproduce el procedimiento, pero produce un experimento diferente y no garantiza las mismas cifras.

## Entorno y dependencias

### Ejecución prevista: Google Colab con Google Drive

Las notebooks utilizan `google.colab`, montan Drive y, en la mayoría de los experimentos, exigen una GPU CUDA mediante `exigir_gpu = True`. La ejecución de referencia registrada utilizó una **NVIDIA Tesla T4**.

Se necesita:

- Una cuenta con acceso a Colab y Google Drive.
- Un entorno Python con PyTorch y torchvision compatibles; las notebooks de entrenamiento aprovechan CUDA.
- Conexión a Internet para instalar dependencias y descargar pesos preentrenados. La descarga completa de TuSimple solo es necesaria para crear o ampliar etiquetas.
- Espacio en Drive para los datos y resultados, y tiempo de GPU para la búsqueda completa. El proyecto no establece un mínimo medido de RAM, almacenamiento ni duración total; la búsqueda puede consumir muchas horas.

Las dependencias importadas o instaladas por las notebooks son:

| Paquetes | Uso |
|---|---|
| `torch`, `torchvision` | Redes, transformaciones y entrenamiento |
| `transformers>=4.46,<5` | CLIP y su procesador |
| `scikit-learn>=1.3` | Validación por grupos, regresión logística y métricas |
| `numpy`, `pandas`, `scipy` | Cálculo, tablas y análisis estadístico |
| `matplotlib`, `pillow`, `tqdm` | Gráficas, imágenes y progreso |
| `huggingface_hub`, `hf_xet` | Descarga de TuSimple en la notebook 01 |
| `accelerate` | Incluido en la instalación de la notebook Zero-Shot |
| `IPython` | Visualización e interacción en notebooks |

En una celda de Colab, antes de ejecutar el flujo, puedes instalar las dependencias adicionales usadas por el proyecto:

```python
%pip install "transformers>=4.46,<5" "scikit-learn>=1.3" numpy pandas scipy matplotlib pillow tqdm huggingface_hub hf_xet accelerate
```

Comprueba el entorno PyTorch antes de entrenar:

```python
import torch
import torchvision

print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

El archivo `results/metrics/evaluacion_final/protocolo_final.json` registra **PyTorch `2.14.1+cu130`** y **Transformers `4.57.6`** para la ejecución guardada. Son valores del registro experimental, no un entorno completo fijado: el repositorio no incluye un archivo de bloqueo con todas las versiones ni una versión de Python documentada. Las instrucciones de instalación anteriores reflejan las dependencias del código y no garantizan resultados idénticos bit a bit.

### Configurar las rutas

1. Copia el proyecto a tu Drive conservando la estructura interna.
2. Abre la notebook correspondiente en Colab. Para las notebooks `04_*` y `07_Evaluacion_Final.ipynb`, selecciona un entorno con GPU.
3. Ejecuta las celdas en orden y concede acceso a Drive cuando se solicite.
4. Ajusta `ruta_proyecto` en **cada notebook** si usas otra ubicación. La ruta predeterminada es:

```python
from pathlib import Path

ruta_proyecto = Path('/content/drive/MyDrive/proyectos_ia/clasificacion_carriles')
```

En la notebook 06 la ruta se construye a partir de `raiz_drive`; ajústala también. El nombre local `ClasificacionCarriles` puede diferir del nombre de la carpeta en Drive: lo importante es que `ruta_proyecto` apunte a la carpeta que contiene `data/` y `results/`.

### Ejecución local

No basta con abrir todas las notebooks en Jupyter sin cambios: muchas importan `google.colab` directamente, y las interfaces de etiquetado 01 y 02 usan `google.colab.output.eval_js`.

Para adaptar las notebooks de entrenamiento y análisis a un entorno local, instala las dependencias anteriores, un par compatible de PyTorch/torchvision para tu equipo y Jupyter; sustituye el montaje de Drive por una ruta local absoluta. En Windows, si los procesos de carga de datos fallan dentro de Jupyter, usa `trabajadores = 0` y, en la evaluación final, `trabajadores_cnn = 0`. Las interfaces 01 y 02 requieren Colab o una adaptación adicional. Este README describe principalmente el flujo original de Colab.

## Cómo reproducir el proyecto

### Opción A: regenerar análisis con los resultados incluidos

Conserva `data/` y `results/`, configura las rutas y ejecuta las notebooks `05_*_Analisis.ipynb`, `06_Comparacion_Global.ipynb` y `08_Analisis_Final.ipynb`. Estas etapas leen los CSV existentes y generan tablas y figuras sin volver a entrenar modelos. La notebook 08 requiere los resultados, predicciones y protocolo final ya incluidos.

### Opción B: repetir la búsqueda y evaluación con los mismos datos

Trabaja en una **copia independiente del proyecto** con `notebooks/` y el mismo `data/processed/recta_curva/`, pero sin copiar `results/`. Así las notebooks generarán nuevas salidas y no recuperarán experimentos ya terminados. Conserva el proyecto original como referencia.

1. Ejecuta `03_AnalisisDataset.ipynb` para validar imágenes y JSON, revisar duplicados y generar los manifiestos.
2. Revisa las incidencias y los pares de similitud visual antes de iniciar experimentos. El informe incluido registra cero incidencias, cero coincidencias directas y cero carpetas de origen compartidas entre splits, pero **64 alertas de similitud visual**. El valor `alertas_visuales_revisadas = True` aparece ya establecido en las notebooks; ese valor no sustituye la revisión de las imágenes.
3. Ejecuta las **siete** notebooks `04_*` de la tabla siguiente, manteniendo sus rejillas de hiperparámetros, semillas y cinco folds.
4. Ejecuta las notebooks `05_*` para inspeccionar cada estrategia. Estos análisis son útiles para revisar resultados, aunque la notebook 06 lee directamente los CSV de búsqueda.
5. Ejecuta `06_Comparacion_Global.ipynb`. Debe encontrar los siete enfoques, las mismas firmas de dataset y los experimentos completos.
6. Revisa las configuraciones seleccionadas y ejecuta `07_Evaluacion_Final.ipynb` una vez cerrado el proceso de selección. `autorizar_evaluacion_test` está actualmente en `True`; comprueba la selección antes de ejecutar todas sus celdas. Mantén `evaluar_test_final = False` en la notebook Zero-Shot para centralizar la prueba final en la 07.
7. Ejecuta `08_Analisis_Final.ipynb` para generar el ranking, matrices de confusión, comparación validación/prueba y análisis de errores compartidos.

| Estrategia | Notebook de experimento | Notebook de análisis |
|---|---|---|
| ResNet18: extractor congelado y cabeza binaria | `04_ResNet18_TL.ipynb` | `05_ResNet18_Analisis.ipynb` |
| MobileNetV2: extractor congelado y cabeza binaria | `04_MobileNetV2_TL.ipynb` | `05_MobileNetV2_Analisis.ipynb` |
| CLIP: similitud imagen-texto, sin ajuste de pesos | `04_CLIP_ZeroShot.ipynb` | `05_CLIP_ZeroShot_Analisis.ipynb` |
| CLIP: embeddings congelados y regresión logística | `04_CLIP_LinearProbe.ipynb` | `05_CLIP_LinearProbe_Analisis.ipynb` |
| CLIP: ajuste parcial del codificador visual | `04_CLIP_FineTuning.ipynb` | `05_CLIP_FineTuning_Analisis.ipynb` |
| ResNet18: ajuste de bloques finales | `04_ResNet18_FineTuning.ipynb` | `05_ResNet18_FineTuning_Analisis.ipynb` |
| MobileNetV2: ajuste de bloques finales | `04_MobileNetV2_FineTuning.ipynb` | `05_MobileNetV2_FineTuning_Analisis.ipynb` |

Todos los nombres de la tabla son relativos a `notebooks/`. Algunas descripciones o mensajes internos aún mencionan la numeración anterior, como «Notebook 09» o «Notebook 10». Para el orden de ejecución utiliza los nombres actuales: comparación global = 06, evaluación final = 07 y análisis final = 08.

### Opción C: crear o ampliar el dataset

En otra copia del proyecto:

1. Ejecuta `01_TuSimpleEtiquetado.ipynb`. Descarga TuSimple mediante `snapshot_download` del repositorio `dotblue/TuSimple` de Hugging Face a `data/raw/tusimple/` y presenta una interfaz de etiquetado manual. Conserva las etiquetas y asigna `train/test` por clase con objetivo aproximado 80/20; permite retomar sesiones.
2. Utiliza `02_Reetiquetado.ipynb` si necesitas revisar o corregir etiquetas.
3. Ejecuta la notebook 03 y revisa sus reportes antes de repetir las etapas 04 a 08.

El reparto por clase de la interfaz no garantiza por sí mismo separación entre secuencias. La notebook 07 rechaza grupos de origen compartidos entre `train` y `test`; si aparecen al crear un conjunto nuevo, resuelve la partición antes de entrenar, vuelve a generar los manifiestos y repite toda la búsqueda. No reutilices las métricas anteriores con etiquetas o particiones distintas.

## Protocolo experimental

- **Desarrollo:** solo las 383 imágenes de `train` participan en la selección. Se usa `StratifiedGroupKFold` con cinco folds y semillas **42, 123 y 2026**. El grupo se obtiene de la carpeta de origen en `raw_file`.
- **Selección:** se comparan las configuraciones por F1 macro de validación, agregando primero los folds por semilla y después las semillas. Cada configuración completa aporta 15 registros.
- **CNN:** entrada de 224 × 224, con preentrenamiento de ImageNet y transformaciones definidas en las notebooks.
- **CLIP:** identificador `openai/clip-vit-base-patch32`, con su procesador. Zero-Shot compara cuatro pares de prompts en inglés; Linear Probe ajusta una regresión logística; Fine-Tuning ajusta una cabeza binaria y bloques visuales finales.
- **Prueba final:** semilla **42**, ajuste con todo `train` y evaluación sobre las mismas 94 imágenes de `test` para los siete enfoques. En los modelos entrenados por épocas se usa la mediana redondeada de la mejor época de los 15 folds seleccionados. Linear Probe se ajusta sobre todo `train` y Zero-Shot reutiliza el prompt seleccionado.
- **Métricas:** exactitud, precisión macro, recall macro, F1 macro, F1 por clase y tiempos. No se deben cambiar hiperparámetros a partir del rendimiento de `test`.

### Rejillas de búsqueda incluidas

| Estrategia | Parámetros variables |
|---|---|
| ResNet18 / MobileNetV2 TL | LR: `0.001, 0.01, 0.0001`; lote: `16, 32, 64`; weight decay: `0.0001, 0.001` |
| ResNet18 / MobileNetV2 Fine-Tuning | LR: `0.00001, 0.000003`; lote: `16, 32`; bloques: `1, 2` |
| CLIP Fine-Tuning | LR: `0.00001, 0.000003`; lote: `16, 32`; bloques: `1, 2` |
| CLIP Linear Probe | `C`: `0.01, 0.1, 1.0, 10.0`; balance de clases: `False, True` |
| CLIP Zero-Shot | Prompts: `geometria`, `carriles`, `trayectoria`, `minimal` |

Los entrenamientos neuronales tienen máximo de 12 épocas y paciencia de 4 durante validación; las variantes Fine-Tuning usan weight decay `0.0001`. CLIP Fine-Tuning aplica un multiplicador de tasa de aprendizaje de `10.0` a la cabeza. Consulta las celdas de configuración para los demás parámetros y transformaciones. Reducir la búsqueda sirve para comprobar el entorno, pero no reproduce la selección completa.

## Salidas y resultados de referencia

| Ruta dentro de `results/` | Contenido |
|---|---|
| `metrics/analisis_dataset/` | Inventario, incidencias, duplicados y manifiestos validados |
| `metrics/busqueda_hiperparametros/` | CSV `*_kfold_detalle.csv` y `*_kfold_resumen.csv` de cada estrategia |
| `metrics/analisis_*/` | Rankings y diagnósticos por estrategia |
| `metrics/comparacion_global/` | `mejores_configuraciones.csv`, `folds_configuraciones_seleccionadas.csv` y controles de completitud |
| `metrics/evaluacion_final/` | `protocolo_final.json` y `resultados_test.csv` |
| `predictions/evaluacion_final/` | `predicciones_test.csv`: etiqueta, predicción y probabilidades por imagen y enfoque |
| `metrics/analisis_final_test/` | Ranking de prueba, errores compartidos y comparación CV/test |
| `figures/` | Figuras de las distintas etapas |

Resultados guardados en `resultados_test.csv`, coincidentes con el artículo al redondear:

| Enfoque | Exactitud | F1 macro |
|---|---:|---:|
| CLIP Fine-Tuning | 0.8404 | 0.8336 |
| ResNet18 Fine-Tuning | 0.8404 | 0.8180 |
| MobileNetV2 TL | 0.7872 | 0.7749 |
| ResNet18 TL | 0.7766 | 0.7241 |
| CLIP Linear Probe | 0.7340 | 0.7171 |
| MobileNetV2 Fine-Tuning | 0.6170 | 0.5948 |
| CLIP Zero-Shot | 0.5638 | 0.5491 |

Son referencias de una ejecución, no resultados garantizados para cualquier entorno. La diferencia entre los mejores modelos es descriptiva sobre una muestra de 94 imágenes; el estudio no establece superioridad estadística concluyente.

## Reanudación, comprobaciones y problemas frecuentes

- **Una búsqueda no vuelve a entrenar:** varias notebooks tienen `omitir_experimentos_completados = True`. Recuperan folds registrados para la misma versión del dataset. Para repetir desde cero, usa la copia con `results/` inicialmente ausente descrita arriba.
- **La evaluación imprime `Recuperado`:** la notebook 07 reutiliza resultados cuando encuentra una fila de métricas y las predicciones completas del enfoque. Esto no es un nuevo entrenamiento.
- **«Ya existe una evaluación final con otro protocolo»:** la 07 compara también las versiones de PyTorch y Transformers con el protocolo guardado. Mantén intacta la referencia y ejecuta la nueva reproducción en una copia con nuevas salidas.
- **Faltan manifiestos o imágenes:** revisa `ruta_proyecto`, copia también los JSON y ejecuta la notebook 03. Los manifiestos contienen rutas relativas al proyecto.
- **No hay GPU:** comprueba `torch.cuda.is_available()` antes de ejecutar la búsqueda. Cambiar `exigir_gpu` modifica las condiciones de ejecución y puede aumentar mucho la duración.
- **Folds incompletos o firmas incompatibles:** completa las siete búsquedas con los mismos datos y semillas antes de ejecutar la comparación global. No mezcles CSV de distintas versiones del dataset.
- **Cambiaste etiquetas o particiones:** regenera manifiestos, búsqueda, comparación y evaluación; los resultados anteriores dejan de corresponder al nuevo conjunto.

Antes de comparar una reproducción con el artículo, verifica los conteos 383/94, las tres semillas, cinco folds por configuración, siete filas finales de métricas y **658 filas de predicciones** (94 × 7). Conserva las firmas de los manifiestos, las configuraciones y las versiones del entorno. Para registrar todas las dependencias de una nueva ejecución, guarda `pip freeze` desde el mismo entorno que ejecutó las notebooks.

Este README se elaboró mediante revisión del artículo, las 20 notebooks, los datos y los resultados incluidos. No constituye una nueva ejecución de los entrenamientos.
