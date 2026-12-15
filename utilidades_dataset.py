from __future__ import annotations

import re

CULTIVOS_OBJETIVO = ("Papa", "Tomate", "Arroz", "Maíz")

PREFIJOS_CULTIVO = (
    "tomato",
    "potato",
    "corn",
    "maize",
    "rice",
    "papa",
    "tomate",
    "maiz",
    "arroz",
)

DISEASE_MAPPING = {
    "healthy": "Sano",
    "health": "Sano",
    "sano": "Sano",
    "early_blight": "Tizón_temprano",
    "late_blight": "Tizón_tardio",
    "bacterial_spot": "Mancha_bacteriana",
    "bacterial_leaf_blight": "Tizón_bacteriano_de_la_hoja",
    "leaf_mold": "Moho_de_la_hoja",
    "septoria_leaf_spot": "Mancha_septoria",
    "spider_mites": "Ácaros_araña_roja",
    "spider_mites_two_spotted_spider_mite": "Ácaros_araña_roja",
    "target_spot": "Mancha_objetivo",
    "yellow_leaf_curl_virus": "Virus_rizamiento_amarillo",
    "mosaic_virus": "Virus_del_mosaico",
    "brown_spot": "Mancha_marrón",
    "narrow_brown_spot": "Mancha_marrón_estrecha",
    "blast": "Añublo_del_arroz",
    "tungro": "Tungro",
    "common_rust": "Roya_común",
    "northern_leaf_blight": "Tizón_norte_de_la_hoja",
    "cercospora_leaf_spot_gray_leaf_spot": "Mancha_gris_de_la_hoja",
    "gray_leaf_spot": "Mancha_gris_de_la_hoja",
    "leaf_smut": "Carbón_de_la_hoja",
    "false_smut": "Falso_carbón",
    "sheath_blight": "Tizón_de_la_vaina",
    "sheath_rot": "Pudrición_de_la_vaina",
    "stem_rot": "Pudrición_del_tallo",
    "bakanae": "Bakanae",
}


def normalizar_estado_salud(nombre: str) -> str:
    """Convierte el nombre de carpeta de salud a una etiqueta limpia en español."""
    if not isinstance(nombre, str) or not nombre.strip():
        return "Desconocido"

    slug = re.sub(r"[^a-z0-9áéíóúñ]+", "_", nombre.strip().lower())
    slug = re.sub(r"_+", "_", slug).strip("_")

    cambio = True
    while cambio:
        cambio = False
        for prefijo in PREFIJOS_CULTIVO:
            if slug.startswith(f"{prefijo}_"):
                slug = slug[len(prefijo) + 1 :]
                cambio = True

    if slug in DISEASE_MAPPING:
        return DISEASE_MAPPING[slug]

    if not slug:
        return "Desconocido"

    return slug.replace("_", " ").strip().capitalize()


def deduplicar_dataframe(df, columna: str = "ruta_unificada"):
    """Conserva una sola fila por imagen física y por identificador."""
    if columna in df.columns:
        df = df.drop_duplicates(subset=[columna], keep="first")
    if "id_imagen" in df.columns:
        df = df.drop_duplicates(subset=["id_imagen"], keep="first")
    return df.reset_index(drop=True)


def columnas_pdi(df) -> list[str]:
    """Devuelve las columnas pdi_feat_* en el orden numérico usado al extraerlas."""
    columnas = [c for c in df.columns if str(c).startswith("pdi_feat_")]
    return sorted(columnas, key=lambda c: int(str(c).split("_")[-1]))
