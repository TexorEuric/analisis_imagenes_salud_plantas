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
MIN_AREA_INSTANCIA = 60          # Filtra micro-artefactos residuales tras Watershed
FACTORES_CALIBRACION = (0.3, 0.5, 0.7)
FACTOR_DISTANCIA_ACTIVO = 0.5    # Factor óptimo seleccionado tras calibración (0.3, 0.5, 0.7)


def leer_imagen_segura(ruta: str) -> np.ndarray | None:
    """Lee imágenes soportando rutas con acentos o caracteres especiales en Windows."""
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
        if datos.size == 0:
            return None
        return cv2.imdecode(datos, cv2.IMREAD_COLOR)
    except Exception:
        return None


def segmentar_mascara_limpia(img_bgr: np.ndarray) -> np.ndarray:
    """
    Aísla el tejido vegetal (hoja y lesiones) del fondo mediante cromaticidad
    en espacio CIELAB (desviación respecto al eje acromático a*=128, b*=128)
    y limpieza morfológica.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_chan = lab[:, :, 1] - 128.0
    b_chan = lab[:, :, 2] - 128.0
    cromaticidad = np.sqrt(a_chan ** 2 + b_chan ** 2)
    croma_u8 = cv2.normalize(cromaticidad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, mask = cv2.threshold(croma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Limpieza morfológica de ruido impulsivo y pequeños huecos internos
    ee_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ee_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_limpia = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ee_open, iterations=1)
    mask_limpia = cv2.morphologyEx(mask_limpia, cv2.MORPH_CLOSE, ee_close, iterations=2)

    # Respaldo si el fondo tiene coloración atípica
    proporcion_fg = np.count_nonzero(mask_limpia) / mask_limpia.size
    if proporcion_fg < 0.02 or proporcion_fg > 0.96:
        gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, mask_alt = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask_limpia = cv2.morphologyEx(mask_alt, cv2.MORPH_CLOSE, ee_close, iterations=2)

    return mask_limpia


def construir_marcadores_watershed(
    mask_limpia: np.ndarray,
    factor_dist: float = FACTOR_DISTANCIA_ACTIVO,
) -> np.ndarray:
    """
    Construcción de marcadores para Watershed:
      - Marcador externo (fondo seguro): Dilatación morfológica de la máscara limpia.
      - Marcador interno (semillas): Distancia Euclidiana (cv2.DIST_L2) umbralizada.
      - Región desconocida: Diferencia entre fondo seguro y primer plano seguro (etiqueta 0).
    """
    ee_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # 1. Marcador externo (fondo seguro)
    fondo_seguro = cv2.dilate(mask_limpia, ee_dil, iterations=3)

    # 2. Marcador interno (semillas mediante Transformada de Distancia Euclidiana)
    dist_transform = cv2.distanceTransform(mask_limpia, cv2.DIST_L2, 5)
    max_dist = float(dist_transform.max())
    if max_dist <= 0:
        markers = np.ones(mask_limpia.shape, dtype=np.int32)
        markers[mask_limpia > 0] = 2
        return markers

    _, primer_plano_seguro = cv2.threshold(
        dist_transform, factor_dist * max_dist, 255, cv2.THRESH_BINARY
    )
    primer_plano_seguro = primer_plano_seguro.astype(np.uint8)

    # Respaldo hacia factor mínimo calibrado (0.3) en hojas muy estrechas (ej. arroz/maíz)
    if np.count_nonzero(primer_plano_seguro) == 0 and factor_dist > min(FACTORES_CALIBRACION):
        _, primer_plano_seguro = cv2.threshold(
            dist_transform, min(FACTORES_CALIBRACION) * max_dist, 255, cv2.THRESH_BINARY
        )
        primer_plano_seguro = primer_plano_seguro.astype(np.uint8)

    # 3. Región desconocida (etiquetada en 0 para que Watershed resuelva fronteras)
    region_desconocida = cv2.subtract(fondo_seguro, primer_plano_seguro)

    # Etiquetado de componentes conexas: fondo seguro = 1, semillas = 2, 3, ...
    _, markers = cv2.connectedComponents(primer_plano_seguro)
    markers = markers + 1
    markers[region_desconocida == 255] = 0

    return markers


def calcular_estadisticas_cielab(lab_img: np.ndarray, mask_bool: np.ndarray) -> dict:
    """Calcula estadísticas descriptivas en canales a* y b* exclusivamente dentro de la máscara."""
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
    Calcula contraste, homogeneidad, energía y correlación sobre el ROI recortado
    de la instancia, anulando el nivel 0 (fondo) en la matriz de co-ocurrencia
    para evitar sesgos en los bordes irregulares.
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

    # Cuantización a [1, levels - 1] para primer plano; 0 queda reservado al fondo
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

    # Descartar pares que involucren píxeles de fondo (nivel 0)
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

    contraste = float(np.mean(graycoprops(glcm, "contrast")[0, slices_validos]))
    homogeneidad = float(np.mean(graycoprops(glcm, "homogeneity")[0, slices_validos]))
    energia = float(np.mean(graycoprops(glcm, "energy")[0, slices_validos]))
    correlacion = float(np.mean(graycoprops(glcm, "correlation")[0, slices_validos]))

    return {
        "glcm_contraste": contraste,
        "glcm_homogeneidad": homogeneidad,
        "glcm_energia": energia,
        "glcm_correlacion": correlacion,
    }


def extraer_vectores_imagen(row: pd.Series) -> tuple[list[dict], dict | None]:
    """Procesa una imagen y retorna sus instancias Watershed (v3) y su región fusionada (v2)."""
    ruta_img = row["ruta_unificada"] if Path(row["ruta_unificada"]).exists() else row["ruta_original"]
    img_bgr = leer_imagen_segura(ruta_img)
    if img_bgr is None:
        return [], None

    img_bgr = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Segmentación y Watershed
    mask_limpia = segmentar_mascara_limpia(img_bgr)
    markers = construir_marcadores_watershed(mask_limpia, factor_dist=FACTOR_DISTANCIA_ACTIVO)
    markers_ws = cv2.watershed(img_bgr.copy(), markers)

    clase_combinada = f"{row['cultivo']}_{row['estado_salud']}"
    meta_base = {
        "id_imagen": row["id_imagen"],
        "dataset_origen": row["dataset_origen"],
        "cultivo": row["cultivo"],
        "estado_salud": row["estado_salud"],
        "clase_combinada": clase_combinada,
        "binario_salud": int(row["binario_salud"]),
    }

    # --- 1) Extracción individualizada por etiqueta aislada (label > 1) -> v3 ---
    filas_v3 = []
    etiquetas_unicas = [lbl for lbl in np.unique(markers_ws) if lbl > 1]

    instancia_idx = 0
    for lbl in etiquetas_unicas:
        mask_inst = markers_ws == lbl
        area_px = int(np.count_nonzero(mask_inst))
        if area_px < MIN_AREA_INSTANCIA:
            continue

        instancia_idx += 1
        feats_lab = calcular_estadisticas_cielab(img_lab, mask_inst)
        feats_glcm = calcular_textura_glcm(img_gray, mask_inst)

        fila = {
            **meta_base,
            "instancia_id": f"{row['id_imagen']}__inst_{instancia_idx}",
            "label_watershed": int(lbl),
            "area_px": area_px,
            **feats_lab,
            **feats_glcm,
        }
        filas_v3.append(fila)

    # --- 2) Extracción sobre región fusionada (sin separación de instancias) -> v2 ---
    mask_fusionada = markers_ws > 1
    area_total = int(np.count_nonzero(mask_fusionada))
    fila_v2 = None
    if area_total >= MIN_AREA_INSTANCIA:
        fila_v2 = {
            **meta_base,
            "num_instancias_ws": len(filas_v3),
            "area_px": area_total,
            **calcular_estadisticas_cielab(img_lab, mask_fusionada),
            **calcular_textura_glcm(img_gray, mask_fusionada),
        }

    return filas_v3, fila_v2


def main():
    if not CSV_UNIFICADO.exists():
        raise FileNotFoundError(f"No se encontró el archivo base: {CSV_UNIFICADO}")

    df_unificado = pd.read_csv(CSV_UNIFICADO)
    print(f"Imágenes cargadas desde {CSV_UNIFICADO.name}: {len(df_unificado)}")
    print(f"Factor de distancia Euclidiana (cv2.DIST_L2) activo: {FACTOR_DISTANCIA_ACTIVO}")

    registros_v3 = []
    registros_v2 = []

    for _, row in tqdm(df_unificado.iterrows(), total=len(df_unificado), desc="Extrayendo vectores Watershed"):
        filas_inst, fila_fus = extraer_vectores_imagen(row)
        registros_v3.extend(filas_inst)
        if fila_fus is not None:
            registros_v2.append(fila_fus)

    df_v3 = pd.DataFrame(registros_v3)
    df_v2 = pd.DataFrame(registros_v2)

    df_v3.to_csv(CSV_SALIDA_V3, index=False, encoding="utf-8")
    df_v2.to_csv(CSV_SALIDA_V2, index=False, encoding="utf-8")

    print("\nExtracción finalizada con éxito.")
    print(f" -> Instancias individualizadas (v3): {len(df_v3)} filas guardadas en {CSV_SALIDA_V3.name}")
    print(f" -> Regiones fusionadas (v2):         {len(df_v2)} filas guardadas en {CSV_SALIDA_V2.name}")
    print("\nDistribución de instancias (v3) por cultivo:")
    print(df_v3["cultivo"].value_counts())


if __name__ == "__main__":
    main()
