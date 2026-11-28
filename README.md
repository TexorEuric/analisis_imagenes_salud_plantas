# Segmentación de Instancias con Transformada Watershed — Equipo 1 (Salud de las Plantas)

Módulo experimental desarrollado para la materia de **Procesamiento Digital de Imágenes (ESCOM - IPN)**[cite: 107]. Implementa la Transformada Watershed controlada por marcadores en Python/OpenCV para separar hojas o lesiones foliares adyacentes (clorosis y necrosis) antes de extraer sus descriptores de color y textura[cite: 108, 109].

## Flujo del Pipeline
1. **Limpieza base (`v2`):** Apertura morfológica (`cv2.MORPH_OPEN`) con kernel elíptico de `5x5` para quitar ruido aislado de la máscara binaria previa[cite: 110].
2. **Construcción de marcadores:**
   - **Marcador externo (fondo seguro):** Dilatación morfológica de la máscara limpia[cite: 108].
   - **Marcador interno (semillas):** Transformada de Distancia Euclidiana (`cv2.DIST_L2`) umbralizada (calibrando factores `0.3`, `0.5` y `0.7`)[cite: 109, 111].
   - **Región desconocida:** Diferencia entre fondo seguro y primer plano seguro (etiquetada en `0`).
3. **Segmentación (`v3_Watershed`):** Ejecución de `cv2.watershed` validando tipos estrictos (`uint8` de 3 canales para la imagen y `int32` de 1 canal para los marcadores)[cite: 109, 110].
4. **Extracción individual de características:** Recorrido por cada etiqueta aislada (`label > 1`) calculando estadísticas en espacio **CIELAB** (canales $a^*$ y $b^*$) y textura **GLCM** (contraste, homogeneidad, energía y correlación) para generar una fila por instancia en `Eq1_Dataset_Vectores_Watershed.csv`[cite: 110, 111].
5. **Validación en clasificador:** Comparativa de exactitud mediante validación cruzada (Random Forest y KNN) entre regiones fusionadas (`v2`) e instancias individualizadas (`v3`)[cite: 111].
