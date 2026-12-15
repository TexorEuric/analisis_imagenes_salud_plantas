from __future__ import annotations

import argparse
import json
from importlib import import_module
from pathlib import Path

import cv2
import joblib
import numpy as np

from utilidades_enfermedad import construir_vector_con_especie, construir_vector_instancias

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "modelos"

RUTA_MODELO_ESPECIE = MODEL_DIR / "modelo_especie.pkl"
RUTA_METADATA_ESPECIE = MODEL_DIR / "especie_metadata.json"
RUTA_MODELO_ENFERMEDAD = MODEL_DIR / "modelo_enfermedad.pkl"
RUTA_METADATA_ENFERMEDAD = MODEL_DIR / "enfermedad_metadata.json"

pdi = import_module("2_extraccion_pdi")
watershed = import_module("02_extraccion_caracteristicas_watershed")

_ARTEFACTOS = None


def cargar_artefactos():
    global _ARTEFACTOS
    if _ARTEFACTOS is not None:
        return _ARTEFACTOS

    requeridos = [
        RUTA_MODELO_ESPECIE,
        RUTA_METADATA_ESPECIE,
        RUTA_MODELO_ENFERMEDAD,
        RUTA_METADATA_ENFERMEDAD,
    ]
    faltantes = [str(ruta) for ruta in requeridos if not ruta.exists()]
    if faltantes:
        raise FileNotFoundError(
            "Faltan artefactos del pipeline. Ejecuta primero los scripts de entrenamiento:\n"
            + "\n".join(f" - {ruta}" for ruta in faltantes)
        )

    _ARTEFACTOS = {
        "modelo_especie": joblib.load(RUTA_MODELO_ESPECIE),
        "meta_especie": json.loads(RUTA_METADATA_ESPECIE.read_text(encoding="utf-8")),
        "modelo_enfermedad": joblib.load(RUTA_MODELO_ENFERMEDAD),
        "meta_enfermedad": json.loads(RUTA_METADATA_ENFERMEDAD.read_text(encoding="utf-8")),
    }
    return _ARTEFACTOS


def construir_vector_especie(img_bgr: np.ndarray, meta_especie: dict) -> np.ndarray:
    vector = np.concatenate([
        pdi.extract_color_histogram(img_bgr),
        pdi.extract_shape_features(img_bgr),
        pdi.extract_texture_glcm(img_bgr),
        pdi.extract_deep_embeddings(img_bgr),
    ]).astype(np.float32)

    features = meta_especie.get("features", [])
    if features and len(vector) != len(features):
        raise ValueError(
            f"El vector de especie tiene {len(vector)} dimensiones y el modelo espera {len(features)}."
        )
    return vector.reshape(1, -1)


def construir_vector_enfermedad(
    img_bgr: np.ndarray,
    especie: str,
    meta_enfermedad: dict,
    factor_dist: float = watershed.FACTOR_DISTANCIA_ACTIVO,
):
    img_segmentacion = cv2.resize(img_bgr, watershed.IMG_SIZE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img_segmentacion, cv2.COLOR_BGR2LAB)
    gris = cv2.cvtColor(img_segmentacion, cv2.COLOR_BGR2GRAY)
    mascara, etiquetas = watershed.segmentar_watershed(img_segmentacion, factor_dist)
    instancias = watershed.describir_instancias(lab, gris, etiquetas)

    if not instancias:
        mascara_bool = mascara > 0
        if np.count_nonzero(mascara_bool) > 0:
            instancias = [{
                "label_watershed": 1,
                "area_px": int(np.count_nonzero(mascara_bool)),
                **watershed.calcular_estadisticas_cielab(lab, mascara_bool),
                **watershed.calcular_textura_glcm(gris, mascara_bool),
            }]

    vector_base = construir_vector_instancias(instancias)
    vector = construir_vector_con_especie(
        vector_base,
        especie,
        meta_enfermedad.get("clases_especie", []),
    )

    features = meta_enfermedad.get("features", [])
    if features and len(vector) != len(features):
        raise ValueError(
            f"El vector de enfermedad tiene {len(vector)} dimensiones y el modelo espera {len(features)}."
        )
    return vector.reshape(1, -1), instancias, etiquetas, mascara


def filtrar_enfermedades(
    probabilidades: np.ndarray,
    clases_enfermedad: list[str],
    especie: str,
    meta_enfermedad: dict,
) -> np.ndarray:
    validas = set(
        meta_enfermedad
        .get("enfermedades_validas_por_especie", {})
        .get(str(especie), [])
    )
    if not validas:
        return probabilidades

    mascara = np.asarray([clase in validas for clase in clases_enfermedad], dtype=bool)
    if not mascara.any():
        return probabilidades

    filtradas = np.where(mascara, probabilidades, 0.0)
    total = float(filtradas.sum())
    if total <= 0:
        return probabilidades
    return filtradas / total


def predecir_array(
    img_bgr: np.ndarray,
    factor_dist: float = watershed.FACTOR_DISTANCIA_ACTIVO,
) -> dict:
    artefactos = cargar_artefactos()
    modelo_especie = artefactos["modelo_especie"]
    meta_especie = artefactos["meta_especie"]
    modelo_enfermedad = artefactos["modelo_enfermedad"]
    meta_enfermedad = artefactos["meta_enfermedad"]

    vector_especie = construir_vector_especie(img_bgr, meta_especie)
    probabilidades_especie = modelo_especie.predict_proba(vector_especie)[0]
    clases_especie = [str(c) for c in getattr(modelo_especie, "classes_", meta_especie["clases"])]
    indice_especie = int(np.argmax(probabilidades_especie))
    especie = clases_especie[indice_especie]

    vector_enfermedad, instancias, etiquetas, mascara = construir_vector_enfermedad(
        img_bgr,
        especie,
        meta_enfermedad,
        factor_dist,
    )
    probabilidades_enfermedad = modelo_enfermedad.predict_proba(vector_enfermedad)[0]
    clases_enfermedad = [
        str(c) for c in getattr(modelo_enfermedad, "classes_", meta_enfermedad["clases_enfermedad"])
    ]
    probabilidades_enfermedad = filtrar_enfermedades(
        probabilidades_enfermedad,
        clases_enfermedad,
        especie,
        meta_enfermedad,
    )
    indice_enfermedad = int(np.argmax(probabilidades_enfermedad))
    enfermedad = clases_enfermedad[indice_enfermedad]

    area_instancias = float(sum(instancia["area_px"] for instancia in instancias))
    cobertura = area_instancias / float(etiquetas.size) if etiquetas.size else 0.0

    return {
        "especie": especie,
        "probabilidades_especie": {
            clase: float(probabilidad)
            for clase, probabilidad in zip(clases_especie, probabilidades_especie)
        },
        "enfermedad": enfermedad,
        "probabilidades_enfermedad": {
            clase: float(probabilidad)
            for clase, probabilidad in zip(clases_enfermedad, probabilidades_enfermedad)
        },
        "especie_usada_para_enfermedad": especie,
        "num_instancias": len(instancias),
        "cobertura": float(cobertura),
        "instancias": instancias,
        "mascara": mascara,
        "etiquetas": etiquetas,
    }


def predecir_imagen(ruta_imagen) -> dict:
    img_bgr = watershed.leer_imagen_segura(str(ruta_imagen))
    if img_bgr is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta_imagen}")

    resultado = predecir_array(img_bgr)
    resultado["cobertura_instancias"] = resultado.pop("cobertura")
    for clave in ("instancias", "mascara", "etiquetas"):
        resultado.pop(clave, None)
    return resultado


def main():
    parser = argparse.ArgumentParser(
        description="Predice especie y enfermedad de una imagen usando la cascada de modelos."
    )
    parser.add_argument("--imagen", required=True, help="Ruta de la imagen a analizar.")
    args = parser.parse_args()

    resultado = predecir_imagen(args.imagen)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
