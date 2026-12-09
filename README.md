# Segmentación de Instancias con Transformada Watershed — Equipo 1 (Salud de las Plantas)

Módulo experimental desarrollado para la materia de **Procesamiento Digital de Imágenes (ESCOM - IPN)**[cite: 107]. Implementa la Transformada Watershed controlada por marcadores en Python/OpenCV para separar hojas o lesiones foliares adyacentes (clorosis y necrosis) antes de extraer sus descriptores de color y textura[cite: 108, 109].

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
