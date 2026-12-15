import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops, label

from utilidades_dataset import deduplicar_dataframe

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UNIFIED_CSV = DATA_DIR / "dataset_unificado.csv"
OUTPUT_CSV = DATA_DIR / "dataset_con_pdi.csv"

# Cargar MobileNetV2 preentrenado en ImageNet (sin la capa de clasificación, pooling global promedio)
print("Cargando modelo MobileNetV2 para extracción de características profundas...")
mobilenet_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(224, 224, 3))

def leer_imagen_segura(ruta):
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
        if datos.size == 0:
            return None
        return cv2.imdecode(datos, cv2.IMREAD_COLOR)
    except Exception:
        return None

def extract_color_histogram(img_bgr):
    """Extrae histograma normalizado en espacio CIELAB (L*, a*, b*) - 8 bins por canal (total 24 features)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    hist_features = []
    for i in range(3):
        hist = cv2.calcHist([lab], [i], None, [8], [0, 256])
        cv2.normalize(hist, hist)
        hist_features.extend(hist.flatten())
    return np.array(hist_features, dtype=np.float32)

def extract_shape_features(img_bgr):
    """Extrae descriptores geométricos y de forma normalizados (invariantes a escala): Área relativa, Perímetro relativo, Circularidad, Solidez, Excentricidad."""
    h, w = img_bgr.shape[:2]
    total_pixels = h * w
    img_diag = np.sqrt(h**2 + w**2)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return np.zeros(5, dtype=np.float32)
    
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    
    if perimeter == 0 or area == 0:
        return np.zeros(5, dtype=np.float32)
        
    # Normalización para hacerlos independientes de la resolución de la imagen
    relative_area = float(area) / total_pixels if total_pixels > 0 else 0.0
    relative_perimeter = float(perimeter) / img_diag if img_diag > 0 else 0.0

    circularity = (4.0 * np.pi * area) / (perimeter ** 2)
    
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / hull_area if hull_area > 0 else 0.0
    
    labeled_mask = label(thresh > 0)
    props = regionprops(labeled_mask)
    eccentricity = 0.0
    if props:
        largest_prop = max(props, key=lambda p: p.area)
        eccentricity = largest_prop.eccentricity

    return np.array([relative_area, relative_perimeter, circularity, solidity, eccentricity], dtype=np.float32)

def extract_texture_glcm(img_bgr):
    """Extrae texturas GLCM (Matriz de Co-ocurrencia de Niveles de Gris) de Haralick (12 features)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_resized = cv2.resize(gray, (128, 128))
    gray_quantized = (gray_resized / 8).astype(np.uint8)  # 32 niveles (0-31)
    
    distances = [1, 3]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    glcm = graycomatrix(gray_quantized, distances=distances, angles=angles, levels=32, symmetric=True, normed=True)
    
    features = []
    properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
    
    for prop in properties:
        val = graycoprops(glcm, prop)
        features.extend([np.mean(val), np.std(val)])
        
    return np.array(features, dtype=np.float32)

def extract_deep_embeddings(img_bgr, target_size=224):
    """Extrae embeddings profundos de 1280 dimensiones usando MobileNetV2 con redimensionamiento Letterbox (preservando aspecto)."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    
    # Calcular escala para letterbox (preservar relación de aspecto)
    scale = min(target_size / h, target_size / w)
    nw, nh = int(w * scale), int(h * scale)
    
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    
    # Crear lienzo cuadrado con relleno negro
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    dx = (target_size - nw) // 2
    dy = (target_size - nh) // 2
    canvas[dy:dy+nh, dx:dx+nw] = resized
    
    img_expanded = np.expand_dims(canvas, axis=0)
    img_preprocessed = preprocess_input(img_expanded)
    
    embedding = mobilenet_model.predict(img_preprocessed, verbose=0)
    return embedding.flatten().astype(np.float32)

def main():
    if not UNIFIED_CSV.exists():
        print(f"Error: No se encuentra el archivo {UNIFIED_CSV}. Ejecute primero el Script 1.")
        return

    df = pd.read_csv(UNIFIED_CSV)
    df = deduplicar_dataframe(df)
    print(f"Cargado dataset unificado con {len(df)} imágenes únicas.")

    feature_records = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extrayendo características PDI híbridas"):
        img_path = row["ruta_unificada"]
        if not os.path.exists(img_path):
            img_path = row.get("ruta_original", "")
        if not os.path.exists(img_path):
            continue

        img_bgr = leer_imagen_segura(img_path)
        if img_bgr is None:
            continue

        # Extracción clásica de PDI
        color_hist = extract_color_histogram(img_bgr)
        shape_feats = extract_shape_features(img_bgr)
        texture_feats = extract_texture_glcm(img_bgr)
        
        # Extracción profunda (MobileNetV2 embeddings con letterbox)
        deep_embeddings = extract_deep_embeddings(img_bgr)

        # Vector Híbrido Unificado (Clásico + Profundo)
        combined_vector = np.concatenate([color_hist, shape_feats, texture_feats, deep_embeddings])

        record = row.to_dict()
        for i, val in enumerate(combined_vector):
            record[f"pdi_feat_{i}"] = float(val)

        feature_records.append(record)

    if not feature_records:
        raise RuntimeError("No se pudo extraer ninguna característica. Verifica las rutas del dataset.")

    df_pdi = pd.DataFrame(feature_records)
    df_pdi.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nExtracción Híbrida PDI + Deep Learning completada.")
    print(f"Dataset enriquecido guardado en: {OUTPUT_CSV}")
    print(f"Dimensiones totales del vector híbrido por imagen: {len(combined_vector)} (24 color + 5 forma normalizada + 12 textura + 1280 embeddings)")

if __name__ == "__main__":
    main()
