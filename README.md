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
   Devuelve un JSON con especie, enfermedad, probabilidades, número de instancias y cobertura. También expone `predecir_array()` para que el backend reutilice el mismo pipeline sobre una imagen ya decodificada.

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

## Interfaz web y API

La aplicación se divide en dos servicios:

- `backend.py` (FastAPI, puerto 8000): valida la imagen, ejecuta Watershed y la cascada de modelos, genera las vistas a 256×256 y agrega la información curada de la enfermedad.
- `app.py` (Flask, puerto 5000): sirve `web/` y reenvía `/api/analizar` al backend mediante `BACKEND_URL` (por defecto `http://127.0.0.1:8000`).

Para levantar ambos servicios con un solo comando:

```bash
chmod +x run.sh
./run.sh
```

Abre [http://127.0.0.1:5000](http://127.0.0.1:5000). Los logs se guardan en `/tmp/analisis_plantas/backend.log` y `/tmp/analisis_plantas/frontend.log`.

También puedes iniciarlos por separado:

```bash
.venv/bin/python -m uvicorn backend:app --host 127.0.0.1 --port 8000
.venv/bin/python app.py
```

### Umbral fijo

La interfaz no permite cambiar el umbral: se usa siempre `0.50`, el mismo `FACTOR_DISTANCIA_ACTIVO` con el que se extrajeron las características de entrenamiento. Cambiarlo en inferencia alteraría la distribución de las instancias y requeriría volver a extraer vectores y reentrenar.

### Respuesta de `/api/analizar`

Incluye `especie`, `enfermedad`, `probabilidades_especie`, `probabilidades_enfermedad`, `num_instancias`, `cobertura`, `umbral`, `instancias`, `vistas` (`original`, `mascara`, `segmentacion`) e `info_enfermedad`.

### Enlaces curados

`data/enlaces_enfermedad.json` relaciona cada etiqueta de enfermedad con una fuente en español (SENASICA, SINAVIMO/SENASA Argentina, CIP, CESAVEMICH o Fertilab). La clase `Sano` no tiene liga.

## Requisitos

```bash
uv pip install -r requirements.txt
```

Dependencias principales: `pandas`, `numpy`, `opencv-python`, `scikit-image`, `scikit-learn`, `joblib`, `matplotlib`, `tensorflow`, `Flask`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `requests`, `Pillow`.

### Versión de scikit-learn

Los modelos de `modelos/` fueron entrenados con `scikit-learn==1.6.1`. Esa versión debe mantenerse para poder cargar los `.pkl`; versiones más nuevas pueden fallar con `ModuleNotFoundError: No module named '_loss'`. `run.sh` verifica la versión y reinstala desde `requirements.txt` si no coincide.

## Nota sobre Arroz

El dataset procesado actualmente contiene Papa, Tomate y Maíz. La clase Arroz permanece contemplada en el código como cultivo objetivo, pero no hay imágenes de Arroz en el dataset seleccionado. Como no se integró el segundo dataset para evitar duplicados y métricas infladas, el Modelo 1 no predice Arroz.
