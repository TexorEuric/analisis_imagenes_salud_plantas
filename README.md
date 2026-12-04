# Sistema Inteligente de Diagnóstico Agrícola y PDI — Equipo 1 (Salud de las Plantas)

Módulo experimental desarrollado para la materia de **Procesamiento Digital de Imágenes (ESCOM - IPN)**. Implementa técnicas avanzadas de Procesamiento Digital de Imágenes (PDI), extracción de características de color (espacio CIELAB), forma (contornos y región), textura (GLCM) y características profundas (Embeddings de **MobileNetV2**), junto con arquitecturas en cascada y Machine Learning enfocadas en **Papas, Tomates, Arroz y Maíz**.

---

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

1. Entorno virtual ubicado en `/Datos/Baul/ISC/7moSemestre/ImageAnalisis/.venv`.
2. Gestión de dependencias con `uv`:
   ```bash
   uv pip install -r requirements.txt
   ```
