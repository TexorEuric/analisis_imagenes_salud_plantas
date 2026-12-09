# Sistema Inteligente de Diagnóstico Agrícola y PDI — Equipo 1 (Salud de las Plantas)

Módulo experimental desarrollado para la materia de **Procesamiento Digital de Imágenes (ESCOM - IPN)**. Implementa técnicas avanzadas de Procesamiento Digital de Imágenes (PDI), extracción de características de color (espacio CIELAB), forma (contornos y región), textura (GLCM) y características profundas (Embeddings de **MobileNetV2**), junto con arquitecturas en cascada y Machine Learning enfocadas en **Papas, Tomates, Arroz y Maíz**.
## Interfaz web

Desde la raíz del proyecto ejecuta estos comandos en PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install Flask Pillow numpy opencv-python
.\.venv\Scripts\python.exe app.py
```

Abre [http://127.0.0.1:5000](http://127.0.0.1:5000). Selecciona una imagen JPG, PNG o WebP de hasta 8 MB y 24 megapíxeles, elige el umbral y pulsa **Analizar imagen**. También puedes pulsar **Usar ejemplo** para analizar una imagen generada de dos hojas que se tocan.

La interfaz compara la imagen procesada a 256 × 256 píxeles, la máscara v2 y las instancias v3. **Cobertura** muestra el porcentaje de píxeles asignados a instancias de al menos 60 píxeles. **Descargar CSV** guarda el área y los descriptores CIELAB y GLCM de esas instancias.

El servidor local analiza las imágenes conforme se cargan. Puedes usarlo sin descargar los datasets. La tipografía Poppins se sirve con el proyecto bajo su [licencia OFL](web/assets/OFL.txt).

## Flujo del Pipeline
1. **Limpieza base (`v2`):** Apertura morfológica (`cv2.MORPH_OPEN`) con kernel elíptico de `5x5` para quitar ruido aislado de la máscara binaria previa[cite: 110].
2. **Construcción de marcadores:**
   - **Marcador externo (fondo seguro):** Dilatación morfológica de la máscara limpia[cite: 108].
   - **Marcador interno (semillas):** Transformada de Distancia Euclidiana (`cv2.DIST_L2`) umbralizada (calibrando factores `0.3`, `0.5` y `0.7`)[cite: 109, 111].
   - **Región desconocida:** Diferencia entre fondo seguro y primer plano seguro (etiquetada en `0`).
3. **Segmentación (`v3_Watershed`):** Ejecución de `cv2.watershed` validando tipos estrictos (`uint8` de 3 canales para la imagen y `int32` de 1 canal para los marcadores)[cite: 109, 110].
4. **Extracción individual de características:** Recorrido por cada etiqueta aislada (`label > 1`) calculando estadísticas en espacio **CIELAB** (canales $a^*$ y $b^*$) y textura **GLCM** (contraste, homogeneidad, energía y correlación) para generar una fila por instancia en `Eq1_Dataset_Vectores_Watershed.csv`[cite: 110, 111].
5. **Validación en clasificador:** Comparativa de exactitud mediante validación cruzada (Random Forest y KNN) entre regiones fusionadas (`v2`) e instancias individualizadas (`v3`)[cite: 111].


## 🏗️ Arquitectura del Pipeline y Checklist de Implementación

El proyecto se divide en 5 módulos secuenciales:

- [x] **Script 1: Unificación Secuencial de Datasets (`1_unificar_dataset.py`)**
  - Verificación y aprovechamiento de caché local mediante `kagglehub` (evita descargas innecesarias si ya existen).
  - Procesamiento secuencial por fases con **pausa interactiva (`input`)** entre datasets para permitir liberar espacio o mover archivos a un disco externo.
  - Filtrado estricto enfocado en 4 cultivos clave: **Papa, Tomate, Arroz y Maíz**, normalizando nombres taxonómicos al español.
  - Generación del archivo tabular maestro `dataset_unificado.csv`.

- [x] **Script 2: Extracción Híbrida de Características PDI + Deep Learning (`2_extraccion_pdi.py`)**
  - Procesamiento digital de imágenes con OpenCV y Scikit-Image.
  - **Características Clásicas:** Histogramas de color en espacio CIELAB ($L^*, a^*, b^*$), descriptores geométricos y de forma (Área, Perímetro, Circularidad, Solidez, Excentricidad) y texturas GLCM de Haralick.
  - **Características Profundas:** Embeddings de 1280 dimensiones extraídos con **MobileNetV2** preentrenado en ImageNet.
  - Generación del vector híbrido unificado guardado en `dataset_con_pdi.csv`.

- [ ] **Script 3: Entrenamiento del Módulo 1 — Clasificador de Especie (`3_entrenar_modulo1.py`)**
  - Aplicación de **Data Augmentation** en entrenamiento.
  - Entrenamiento de modelo de Machine Learning (Random Forest / XGBoost) para la Clase 1 (Especie: Papa, Tomate, Arroz, Maíz o Desconocida).
  - Generación del modelo serializado `modelo_modulo1.pkl`.

- [ ] **Script 4: Entrenamiento del Módulo 2 — Clasificador de Salud en Cascada (`4_entrenar_modulo2.py`)**
  - Entrenamiento del modelo en cascada para la Clase 2 (Estado de salud / Enfermedad específica).
  - Entrada: Vector híbrido (PDI + MobileNetV2) + Salida de probabilidades del Módulo 1.
  - Generación del modelo serializado `modelo_modulo2.pkl`.

- [ ] **Script 5: Interfaz Gráfica y Pipeline de Inferencia (`5_app_gui.py`)**
  - Interfaz gráfica moderna desarrollada con **CustomTkinter**.
  - Carga de imágenes nuevas, ejecución en tiempo real de PDI + MobileNetV2, inferencia en cascada (Módulo 1 $\rightarrow$ Módulo 2) y visualización clara del diagnóstico agronómico.

---

## 🚀 Requisitos y Configuración Local

1. Entorno virtual ubicado en ``.
2. Gestión de dependencias con `uv`:
   ```bash
   uv pip install -r requirements.txt
   ```
