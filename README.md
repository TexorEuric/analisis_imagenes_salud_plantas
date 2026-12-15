# Sistema Inteligente de Diagnóstico Agrícola y PDI — Equipo 1 (Salud de las Plantas)

Módulo experimental para la materia de **Procesamiento Digital de Imágenes (ESCOM - IPN)**. Implementa técnicas de PDI, extracción de características de color (CIELAB), forma, textura (GLCM) y embeddings profundos con **MobileNetV2**, junto con una arquitectura en cascada de dos modelos para **especie** y **enfermedad** en los cultivos disponibles: Papa, Tomate y Maíz.

## Arquitectura de la cascada

1. **Modelo de especie:** usa el vector híbrido de `2_extraccion_pdi.py` (color + forma + textura + embeddings MobileNetV2).
2. **Modelo de enfermedad:** usa las instancias de Watershed v3 de `02_extraccion_caracteristicas_watershed.py`, agregadas por imagen, más la **especie predicha** por el Modelo 1 como feature.
3. **Filtro de coherencia:** en inferencia se descartan enfermedades que no existen para la especie predicha.
4. **Pipeline final:** recibe una imagen, ejecuta ambos modelos y devuelve especie y enfermedad.

Los modelos se guardan en `modelos/`:

```text
modelos/
├── modelo_especie.pkl
├── modelo_enfermedad.pkl
├── especie_metadata.json
└── enfermedad_metadata.json
```

## Flujo del pipeline

1. **Unificación y limpieza (`1_unificar_dataset.py`)**
   - Procesa únicamente el dataset `rajibdpi/plant-disease-dataset`.
   - Filtra los cultivos objetivo; el dataset actual contiene Papa, Tomate y Maíz.
   - Deduplica imágenes repetidas por origen.
   - Quita prefijos de cultivo de `estado_salud` y normaliza las etiquetas al español.
   - Modo de depuración sin volver a descargar:
     ```bash
     python 1_unificar_dataset.py --solo-depurar
     ```

2. **Extracción de características de especie (`2_extraccion_pdi.py`)**
   - Genera `data/dataset_con_pdi.csv`.
   - Vector híbrido de 1321 dimensiones: 24 color + 5 forma + 12 textura + 1280 embeddings MobileNetV2.

3. **Extracción de características de enfermedad (`02_extraccion_caracteristicas_watershed.py`)**
   - Segmenta con Watershed y genera:
     - `data/Eq1_Dataset_Vectores_Fusionadas_v2.csv` (una fila por imagen).
     - `data/Eq1_Dataset_Vectores_Watershed.csv` (una fila por instancia).
   - El Modelo 2 usa las instancias v3 agregadas por imagen.

4. **Entrenamiento del Modelo 1 — especie (`3_entrenar_modulo1.py`)**
   - Objetivo: `cultivo`.
   - No usa `estado_salud`, `binario_salud` ni `clase_combinada`.
   - Validación con `StratifiedGroupKFold` agrupada por `id_imagen`.
   - Genera predicciones out-of-fold en `data/predicciones_oof_especie.csv`.
   - Guarda `modelos/modelo_especie.pkl` y `modelos/especie_metadata.json`.

5. **Entrenamiento del Modelo 2 — enfermedad (`4_entrenar_modulo2.py`)**
   - Objetivo: `estado_salud` limpio, sin prefijo de cultivo.
   - Features: instancias v3 agregadas + one-hot de la especie predicha OOF.
   - Guarda el mapa de enfermedades válidas por especie para el filtro de inferencia.
   - Guarda `modelos/modelo_enfermedad.pkl` y `modelos/enfermedad_metadata.json`.

6. **Inferencia (`5_pipeline_inferencia.py`)**
   ```bash
   python 5_pipeline_inferencia.py --imagen ruta/a/hoja.jpg
   ```
   Devuelve un JSON con especie, enfermedad, probabilidades, número de instancias y cobertura.

## Decisión sobre el segundo dataset

Solo se utiliza `rajibdpi/plant-disease-dataset`. Se decidió no integrar `samareshkumar/multipleplantdiseases` porque ambos derivan de PlantVillage y pueden compartir imágenes. Agregar el segundo dataset sin una deduplicación por contenido habría podido colocar la misma imagen en entrenamiento y prueba, inflando artificialmente las métricas. Para mantener una evaluación honesta y un pipeline más simple, se conserva un único dataset con deduplicación por ruta e identificador. Si en el futuro se integra el segundo dataset, deberá hacerse con hash de contenido y separación explícita de conjuntos de entrenamiento, validación y prueba.

## Ejecución completa

```bash
python 1_unificar_dataset.py --solo-depurar
python 2_extraccion_pdi.py
python 02_extraccion_caracteristicas_watershed.py
python 3_entrenar_modulo1.py
python 4_entrenar_modulo2.py
python 5_pipeline_inferencia.py --imagen ruta/a/hoja.jpg
```

Si el dataset aún no está descargado, ejecuta primero `python 1_unificar_dataset.py` sin `--solo-depurar`.

## Interfaz web

La interfaz actual (`app.py`) sirve para visualizar la segmentación Watershed y descargar descriptores de instancias. No ejecuta todavía la cascada de modelos. Para levantarla:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Abre [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Requisitos

```bash
uv pip install -r requirements.txt
```

Dependencias principales: `pandas`, `numpy`, `opencv-python`, `scikit-image`, `scikit-learn`, `joblib`, `matplotlib`, `tensorflow`, `Flask`, `Pillow`.

## Nota sobre Arroz

El dataset procesado actualmente contiene Papa, Tomate y Maíz. La clase Arroz permanece contemplada en el código como cultivo objetivo, pero no hay imágenes de Arroz en el dataset seleccionado. Como no se integró el segundo dataset para evitar duplicados y métricas infladas, el Modelo 1 no predice Arroz.
