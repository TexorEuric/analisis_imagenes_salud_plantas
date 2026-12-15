from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES_INSTANCIA = [
    "area_px",
    "lab_a_media",
    "lab_a_std",
    "lab_a_mediana",
    "lab_a_iqr",
    "lab_a_asimetria",
    "lab_b_media",
    "lab_b_std",
    "lab_b_mediana",
    "lab_b_iqr",
    "lab_b_asimetria",
    "glcm_contraste",
    "glcm_homogeneidad",
    "glcm_energia",
    "glcm_correlacion",
]

FEATURES_AGREGADAS = (
    ["num_instancias", "area_total", "area_media", "area_max"]
    + [f"{nombre}_media" for nombre in FEATURES_INSTANCIA]
    + [f"{nombre}_std" for nombre in FEATURES_INSTANCIA]
)

COLUMNAS_META = ["cultivo", "estado_salud", "dataset_origen", "binario_salud"]


def agregar_dataframe_v3(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las instancias Watershed v3 a una fila por imagen."""
    if "instancia_id" in df.columns:
        df = df.drop_duplicates(subset=["instancia_id"], keep="first")

    agrupado = df.groupby("id_imagen", sort=False)
    estadisticas = agrupado[FEATURES_INSTANCIA].agg(["mean", "std"])
    estadisticas.columns = [
        f"{columna}_{'media' if estadistica == 'mean' else 'std'}"
        for columna, estadistica in estadisticas.columns
    ]
    estadisticas = estadisticas.fillna(0.0)

    extra = agrupado.agg(
        num_instancias=("instancia_id", "nunique")
        if "instancia_id" in df.columns
        else ("area_px", "size"),
        area_total=("area_px", "sum"),
        area_media=("area_px", "mean"),
        area_max=("area_px", "max"),
    )

    columnas_meta = [c for c in COLUMNAS_META if c in df.columns]
    meta = agrupado[columnas_meta].first()

    resultado = pd.concat([meta, extra, estadisticas], axis=1).reset_index()
    return resultado[["id_imagen", *columnas_meta, *FEATURES_AGREGADAS]]


def agregar_instancias(instancias: list[dict]) -> dict:
    """Calcula las mismas features agregadas que se usan en entrenamiento."""
    if not instancias:
        return {nombre: 0.0 for nombre in FEATURES_AGREGADAS}

    areas = np.asarray([float(i["area_px"]) for i in instancias], dtype=np.float64)
    resultado = {
        "num_instancias": float(len(instancias)),
        "area_total": float(areas.sum()),
        "area_media": float(areas.mean()),
        "area_max": float(areas.max()),
    }

    for nombre in FEATURES_INSTANCIA:
        valores = np.asarray([float(i[nombre]) for i in instancias], dtype=np.float64)
        resultado[f"{nombre}_media"] = float(valores.mean())
        resultado[f"{nombre}_std"] = float(valores.std(ddof=1)) if valores.size > 1 else 0.0

    return {nombre: resultado[nombre] for nombre in FEATURES_AGREGADAS}


def construir_vector_instancias(instancias: list[dict]) -> np.ndarray:
    """Devuelve el vector agregado de una imagen en el orden de FEATURES_AGREGADAS."""
    agregado = agregar_instancias(instancias)
    return np.asarray([agregado[nombre] for nombre in FEATURES_AGREGADAS], dtype=np.float32)


def construir_matriz_con_especie(
    df: pd.DataFrame,
    columnas_base: list[str],
    clases_especie: list[str],
    columna_especie: str = "especie_predicha",
) -> np.ndarray:
    """Concatena las features de enfermedad con un one-hot de la especie."""
    base = df[columnas_base].to_numpy(dtype=np.float32)
    valores = df[columna_especie].astype(str).to_numpy()
    onehot = np.zeros((len(df), len(clases_especie)), dtype=np.float32)
    for indice, clase in enumerate(clases_especie):
        onehot[:, indice] = (valores == str(clase)).astype(np.float32)
    return np.hstack([base, onehot])


def construir_vector_con_especie(
    vector_enfermedad: np.ndarray,
    especie: str,
    clases_especie: list[str],
) -> np.ndarray:
    """Concatena un vector agregado de una imagen con el one-hot de la especie."""
    onehot = np.asarray(
        [1.0 if str(especie) == str(clase) else 0.0 for clase in clases_especie],
        dtype=np.float32,
    )
    return np.concatenate([vector_enfermedad.astype(np.float32), onehot])
