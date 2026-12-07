import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops

# =============================================================================
# CONFIGURACIÓN DE RUTAS Y PARÁMETROS CALIBRADOS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_UNIFICADO = DATA_DIR / "dataset_unificado.csv"

CSV_SALIDA_V3 = DATA_DIR / "Eq1_Dataset_Vectores_Watershed.csv"
CSV_SALIDA_V2 = DATA_DIR / "Eq1_Dataset_Vectores_Fusionadas_v2.csv"

IMG_SIZE = (256, 256)
MIN_AREA_INSTANCIA = 60
FACTORES_CALIBRACION = (0.3, 0.5, 0.7)
FACTOR_DISTANCIA_ACTIVO = 0.5


def leer_imagen_segura(ruta: str) -> np.ndarray | None:
    """Lee imágenes soportando rutas con acentos o caracteres especiales en Windows."""
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
        if datos.size == 0:
            return None
        return cv2.imdecode(datos, cv2.IMREAD_COLOR)
    except Exception:
        return None


def limpieza_base_v2(img_bgr: np.ndarray) -> np.ndarray:
    """
    Limpieza base (v2):
      1. Genera máscara binaria previa por cromaticidad CIELAB + Otsu.
      2. Aplica apertura morfológica (cv2.MORPH_OPEN) con kernel elíptico 5x5
         para eliminar ruido aislado.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_chan = lab[:, :, 1] - 128.0
    b_chan = lab[:, :, 2] - 128.0
    cromaticidad = np.sqrt(a_chan ** 2 + b_chan ** 2)
    croma_u8 = cv2.normalize(cromaticidad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, mask_previa = cv2.threshold(croma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Apertura morfológica con kernel elíptico 5x5 para quitar ruido aislado
    ee_eliptico_5x5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_limpia_v2 = cv2.morphologyEx(mask_previa, cv2.MORPH_OPEN, ee_eliptico_5x5, iterations=1)

    # Respaldo si el fondo tiene coloración atípica
    proporcion_fg = np.count_nonzero(mask_limpia_v2) / mask_limpia_v2.size
    if proporcion_fg < 0.02 or proporcion_fg > 0.96:
        gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, mask_alt = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask_limpia_v2 = cv2.morphologyEx(mask_alt, cv2.MORPH_OPEN, ee_eliptico_5x5, iterations=1)

    return mask_limpia_v2


def construir_marcadores(
    mask_limpia_v2: np.ndarray,
    factor_dist: float = FACTOR_DISTANCIA_ACTIVO,
) -> np.ndarray:
    """
    Construcción de marcadores:
      - Marcador externo (fondo seguro): Dilatación morfológica de la máscara limpia.
      - Marcador interno (semillas): Transformada de Distancia Euclidiana (cv2.DIST_L2)
        umbralizada (calibrada en factores 0.3, 0.5 y 0.7).
      - Región desconocida: Diferencia entre fondo seguro y primer plano seguro (etiqueta 0).
    """
    ee_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # 1. Marcador externo (fondo seguro)
    fondo_seguro = cv2.dilate(mask_limpia_v2, ee_dil, iterations=3)

    # 2. Marcador interno (semillas por Distancia Euclidiana cv2.DIST_L2)
    dist_transform = cv2.distanceTransform(mask_limpia_v2, cv2.DIST_L2, 5)
    max_dist = float(dist_transform.max())
    if max_dist <= 0:
        markers = np.ones(mask_limpia_v2.shape, dtype=np.int32)
        markers[mask_limpia_v2 > 0] = 2
        return markers

    _, primer_plano_seguro = cv2.threshold(
        dist_transform, factor_dist * max_dist, 255, cv2.THRESH_BINARY
    )
    primer_plano_seguro = primer_plano_seguro.astype(np.uint8)

    # Respaldo al factor mínimo calibrado (0.3) si la hoja es demasiado delgada
    if np.count_nonzero(primer_plano_seguro) == 0 and factor_dist > min(FACTORES_CALIBRACION):
        _, primer_plano_seguro = cv2.threshold(
            dist_transform, min(FACTORES_CALIBRACION) * max_dist, 255, cv2.THRESH_BINARY
        )
        primer_plano_seguro = primer_plano_seguro.astype(np.uint8)

    # 3. Región desconocida etiquetada en 0
    region_desconocida = cv2.subtract(fondo_seguro, primer_plano_seguro)

    # Etiquetado de semillas: fondo seguro = 1, semillas = 2, 3, ..., región desconocida = 0
    _, markers = cv2.connectedComponents(primer_plano_seguro)
    markers = markers.astype(np.int32) + np.int32(1)
    markers[region_desconocida == 255] = np.int32(0)

    return markers


def ejecutar_watershed_estricto(img_bgr: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """
    Segmentación (v3_Watershed):
    Valida estrictamente que la imagen sea uint8 de 3 canales y los marcadores
    sean int32 de 1 canal con las mismas dimensiones espaciales antes de ejecutar cv2.watershed.
    """
    # Normalización defensiva y validación estricta de la imagen (uint8, 3 canales)
    if img_bgr.ndim == 2:
        img_validada = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
        img_validada = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    else:
        img_validada = img_bgr

    if img_validada.dtype != np.uint8:
        img_validada = np.clip(img_validada, 0, 255).astype(np.uint8)

    assert (
        isinstance(img_validada, np.ndarray)
        and img_validada.dtype == np.uint8
        and img_validada.ndim == 3
        and img_validada.shape[2] == 3
    ), f"Error de validación en imagen: esperado uint8 de 3 canales, recibido {img_validada.dtype} {img_validada.shape}"

    # Validación estricta de los marcadores (int32, 1 canal)
    if markers.ndim == 3 and markers.shape[2] == 1:
        markers_validados = markers[:, :, 0]
    else:
        markers_validados = markers

    if markers_validados.dtype != np.int32:
        markers_validados = markers_validados.astype(np.int32)

    assert (
        isinstance(markers_validados, np.ndarray)
        and markers_validados.dtype == np.int32
        and markers_validados.ndim == 2
        and markers_validados.shape == img_validada.shape[:2]
    ), f"Error de validación en marcadores: esperado int32 2D {img_validada.shape[:2]}, recibido {markers_validados.dtype} {markers_validados.shape}"

    return cv2.watershed(img_validada.copy(), markers_validados.copy())


def calcular_estadisticas_cielab(lab_img: np.ndarray, mask_bool: np.ndarray) -> dict:
    """Calcula estadísticas en espacio CIELAB (canales a* y b*) para la instancia."""
    a_vals = lab_img[:, :, 1][mask_bool].astype(np.float64)
    b_vals = lab_img[:, :, 2][mask_bool].astype(np.float64)

    a_std = float(np.std(a_vals))
    b_std = float(np.std(b_vals))

    a_skew = float(skew(a_vals)) if a_std > 1e-6 else 0.0
    b_skew = float(skew(b_vals)) if b_std > 1e-6 else 0.0

    return {
        "lab_a_media": float(np.mean(a_vals)),
        "lab_a_std": a_std,
        "lab_a_mediana": float(np.median(a_vals)),
        "lab_a_iqr": float(np.percentile(a_vals, 75) - np.percentile(a_vals, 25)),
        "lab_a_asimetria": a_skew,
        "lab_b_media": float(np.mean(b_vals)),
        "lab_b_std": b_std,
        "lab_b_mediana": float(np.median(b_vals)),
        "lab_b_iqr": float(np.percentile(b_vals, 75) - np.percentile(b_vals, 25)),
        "lab_b_asimetria": b_skew,
    }


def calcular_textura_glcm(gray_img: np.ndarray, mask_bool: np.ndarray, levels: int = 32) -> dict:
    """
    Calcula textura GLCM (contraste, homogeneidad, energía y correlación)
    sobre la instancia aislada excluyendo el fondo (nivel 0).
    """
    ys, xs = np.where(mask_bool)
    if ys.size < 4:
        return {
            "glcm_contraste": 0.0,
            "glcm_homogeneidad": 1.0,
            "glcm_energia": 1.0,
            "glcm_correlacion": 0.0,
        }

    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1

    roi_gray = gray_img[y0:y1, x0:x1]
    roi_mask = mask_bool[y0:y1, x0:x1]

    quantized = np.zeros_like(roi_gray, dtype=np.uint8)
    fg = roi_gray[roi_mask].astype(np.float32)
    quantized[roi_mask] = np.floor(fg * (levels - 1) / 255.0).astype(np.uint8) + 1

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=False,
    ).astype(np.float64)

    glcm[0, :, :, :] = 0.0
    glcm[:, 0, :, :] = 0.0

    sumas = glcm.sum(axis=(0, 1), keepdims=True)
    slices_validos = sumas[0, 0, 0, :] > 0
    if not np.any(slices_validos):
        return {
            "glcm_contraste": 0.0,
            "glcm_homogeneidad": 1.0,
            "glcm_energia": 1.0,
            "glcm_correlacion": 0.0,
        }

    glcm = np.where(sumas > 0, glcm / np.maximum(sumas, 1.0), 0.0)

    return {
        "glcm_contraste": float(np.mean(graycoprops(glcm, "contrast")[0, slices_validos])),
        "glcm_homogeneidad": float(np.mean(graycoprops(glcm, "homogeneity")[0, slices_validos])),
        "glcm_energia": float(np.mean(graycoprops(glcm, "energy")[0, slices_validos])),
        "glcm_correlacion": float(np.mean(graycoprops(glcm, "correlation")[0, slices_validos])),
    }


def calibrar_factores_distancia(df_muestra: pd.DataFrame) -> None:
    """Evalúa los factores 0.3, 0.5 y 0.7 sobre una submuestra para documentar la calibración."""
    print("\nCalibrando factores de Transformada de Distancia Euclidiana (0.3, 0.5, 0.7)...")
    for factor in FACTORES_CALIBRACION:
        conteos = []
        for _, row in df_muestra.iterrows():
            ruta = row["ruta_unificada"] if Path(row["ruta_unificada"]).exists() else row["ruta_original"]
            img = leer_imagen_segura(ruta)
            if img is None:
                continue
            img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
            mask_v2 = limpieza_base_v2(img)
            markers = construir_marcadores(mask_v2, factor_dist=factor)
            ws = ejecutar_watershed_estricto(img, markers)
            inst_validas = [
                lbl for lbl in np.unique(ws)
                if lbl > 1 and np.count_nonzero(ws == lbl) >= MIN_AREA_INSTANCIA
            ]
            conteos.append(len(inst_validas))
        promedio = float(np.mean(conteos)) if conteos else 0.0
        print(f"  - Factor {factor:.1f} -> Promedio de instancias aisladas por imagen: {promedio:.2f}")


def extraer_vectores_imagen(row: pd.Series) -> tuple[list[dict], dict | None]:
    """Ejecuta el flujo completo v2 y v3_Watershed para una imagen."""
    ruta_img = row["ruta_unificada"] if Path(row["ruta_unificada"]).exists() else row["ruta_original"]
    img_bgr = leer_imagen_segura(ruta_img)
    if img_bgr is None:
        return [], None

    img_bgr = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Limpieza base (v2): Apertura morfológica con kernel elíptico 5x5
    mask_limpia_v2 = limpieza_base_v2(img_bgr)

    # 2. Construcción de marcadores y Segmentación (v3_Watershed) con validación estricta
    markers = construir_marcadores(mask_limpia_v2, factor_dist=FACTOR_DISTANCIA_ACTIVO)
    markers_ws = ejecutar_watershed_estricto(img_bgr, markers)

    clase_combinada = f"{row['cultivo']}_{row['estado_salud']}"
    meta_base = {
        "id_imagen": row["id_imagen"],
        "dataset_origen": row["dataset_origen"],
        "cultivo": row["cultivo"],
        "estado_salud": row["estado_salud"],
        "clase_combinada": clase_combinada,
        "binario_salud": int(row["binario_salud"]),
    }

    # 3. Extracción individual de características: recorrido por cada etiqueta aislada (label > 1)
    filas_v3 = []
    etiquetas_aisladas = [lbl for lbl in np.unique(markers_ws) if lbl > 1]

    instancia_idx = 0
    for lbl in etiquetas_aisladas:
        mask_instancia = markers_ws == lbl
        area_px = int(np.count_nonzero(mask_instancia))
        if area_px < MIN_AREA_INSTANCIA:
            continue

        instancia_idx += 1
        feats_lab = calcular_estadisticas_cielab(img_lab, mask_instancia)
        feats_glcm = calcular_textura_glcm(img_gray, mask_instancia)

        filas_v3.append({
            **meta_base,
            "instancia_id": f"{row['id_imagen']}__inst_{instancia_idx}",
            "label_watershed": int(lbl),
            "area_px": area_px,
            **feats_lab,
            **feats_glcm,
        })

    # 4. Vector de región fusionada (v2) sobre la máscara limpia 5x5
    mask_v2_bool = mask_limpia_v2 > 0
    area_v2 = int(np.count_nonzero(mask_v2_bool))
    fila_v2 = None
    if area_v2 >= MIN_AREA_INSTANCIA:
        fila_v2 = {
            **meta_base,
            "num_instancias_ws": len(filas_v3),
            "area_px": area_v2,
            **calcular_estadisticas_cielab(img_lab, mask_v2_bool),
            **calcular_textura_glcm(img_gray, mask_v2_bool),
        }

    return filas_v3, fila_v2


def main():
    if not CSV_UNIFICADO.exists():
        raise FileNotFoundError(f"No se encontró el archivo base: {CSV_UNIFICADO}")

    df_unificado = pd.read_csv(CSV_UNIFICADO)
    print(f"Imágenes cargadas desde {CSV_UNIFICADO.name}: {len(df_unificado)}")

    # Calibración rápida sobre 100 muestras estratificadas
    muestra_cal = df_unificado.sample(n=min(100, len(df_unificado)), random_state=42)
    calibrar_factores_distancia(muestra_cal)
    print(f"\nEjecutando extracción con factor activo: {FACTOR_DISTANCIA_ACTIVO}")

    registros_v3 = []
    registros_v2 = []

    for _, row in tqdm(df_unificado.iterrows(), total=len(df_unificado), desc="Procesando v2 y v3_Watershed"):
        filas_inst, fila_fus = extraer_vectores_imagen(row)
        registros_v3.extend(filas_inst)
        if fila_fus is not None:
            registros_v2.append(fila_fus)

    df_v3 = pd.DataFrame(registros_v3)
    df_v2 = pd.DataFrame(registros_v2)

    df_v3.to_csv(CSV_SALIDA_V3, index=False, encoding="utf-8")
    df_v2.to_csv(CSV_SALIDA_V2, index=False, encoding="utf-8")

    print("\nProceso completado correctamente:")
    print(f" -> v3 (Instancias Watershed): {len(df_v3)} filas en {CSV_SALIDA_V3}")
    print(f" -> v2 (Regiones fusionadas):   {len(df_v2)} filas en {CSV_SALIDA_V2}")


if __name__ == "__main__":
    main()
