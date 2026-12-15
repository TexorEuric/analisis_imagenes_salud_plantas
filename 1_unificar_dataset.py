import argparse
import os
import shutil
from pathlib import Path
import pandas as pd
import kagglehub

from utilidades_dataset import CULTIVOS_OBJETIVO, normalizar_estado_salud

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UNIFIED_DIR = DATA_DIR / "unificado"
CSV_PATH = DATA_DIR / "dataset_unificado.csv"

CROP_MAPPING = {
    "potato": "Papa",
    "potatoes": "Papa",
    "papa": "Papa",
    "tomato": "Tomate",
    "tomatoes": "Tomate",
    "tomate": "Tomate",
    "rice": "Arroz",
    "arroz": "Arroz",
    "corn": "Maíz",
    "maize": "Maíz",
    "maiz": "Maíz",
    "maíz": "Maíz",
}

def construir_id(dataset_name, cultivo, estado_salud, ruta):
    return f"{dataset_name}_{cultivo}_{estado_salud}_{Path(str(ruta)).name}"


def process_dataset(ds_path, dataset_name, records):
    """Explora recursivamente o por estructura de carpetas el dataset y extrae imágenes de Papas, Tomates, Arroz y Maíz."""
    valid_extensions = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

    for root, dirs, files in os.walk(ds_path):
        root_path = Path(root)
        parts = [p.lower() for p in root_path.parts]

        matched_crop = None
        for part in parts:
            for eng_crop, esp_crop in CROP_MAPPING.items():
                if eng_crop in part:
                    matched_crop = esp_crop
                    break
            if matched_crop:
                break

        if not matched_crop:
            continue

        folder_name = root_path.name
        health_status = normalizar_estado_salud(folder_name)

        if folder_name.lower() in CROP_MAPPING:
            continue

        images = [f for f in files if Path(f).suffix in valid_extensions]
        if not images:
            continue

        print(f"[{dataset_name}] Cultivo: {matched_crop} | Salud: {health_status} | Imágenes encontradas: {len(images)}")

        for img_name in images:
            src_img_path = root_path / img_name
            dest_folder = UNIFIED_DIR / matched_crop / folder_name
            dest_folder.mkdir(parents=True, exist_ok=True)
            dest_img_path = dest_folder / img_name

            if not dest_img_path.exists():
                shutil.copy2(src_img_path, dest_img_path)

            records.append({
                "id_imagen": construir_id(dataset_name, matched_crop, health_status, dest_img_path),
                "dataset_origen": dataset_name,
                "ruta_original": str(src_img_path),
                "ruta_unificada": str(dest_img_path),
                "cultivo": matched_crop,
                "estado_salud": health_status,
                "binario_salud": int(health_status == "Sano"),
            })


def depurar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplica imágenes, descarta cultivos no objetivo y normaliza la salud."""
    df = df.copy()
    df["estado_salud"] = df["estado_salud"].map(normalizar_estado_salud)
    df["binario_salud"] = (df["estado_salud"] == "Sano").astype(int)
    df["cultivo"] = df["cultivo"].astype(str).str.strip()
    df = df[df["cultivo"].isin(CULTIVOS_OBJETIVO)]
    df = df[df["ruta_unificada"].map(lambda ruta: Path(str(ruta)).exists())]
    df = df.drop_duplicates(subset=["ruta_unificada"], keep="first")
    df["id_imagen"] = df.apply(
        lambda fila: construir_id(
            fila["dataset_origen"],
            fila["cultivo"],
            fila["estado_salud"],
            fila["ruta_unificada"],
        ),
        axis=1,
    )
    df = df.drop_duplicates(subset=["id_imagen"], keep="first")
    columnas = [
        "id_imagen",
        "dataset_origen",
        "ruta_original",
        "ruta_unificada",
        "cultivo",
        "estado_salud",
        "binario_salud",
    ]
    return df[columnas].reset_index(drop=True)


def imprimir_resumen(antes: int, df: pd.DataFrame) -> None:
    print(f"Registros leídos:                 {antes}")
    print(f"Registros únicos conservados:     {len(df)}")
    print(f"Registros descartados:            {antes - len(df)}")
    print("\nDistribución por cultivo:")
    print(df["cultivo"].value_counts())
    print("\nDistribución por estado de salud:")
    print(df["estado_salud"].value_counts())


def depurar_csv_existente() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"No se encontró {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    df_depurado = depurar_dataframe(df)
    df_depurado.to_csv(CSV_PATH, index=False, encoding="utf-8")
    imprimir_resumen(len(df), df_depurado)
    print(f"\nDataset depurado guardado en: {CSV_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Unifica y depura el dataset de hojas.")
    parser.add_argument(
        "--solo-depurar",
        action="store_true",
        help="Depura el dataset_unificado.csv existente sin volver a descargar ni copiar imágenes.",
    )
    args = parser.parse_args()

    if args.solo_depurar:
        depurar_csv_existente()
        return

    UNIFIED_DIR.mkdir(parents=True, exist_ok=True)
    all_records = []

    print("Verificando / Descargando Dataset 1: rajibdpi/plant-disease-dataset...")
    path1 = kagglehub.dataset_download("rajibdpi/plant-disease-dataset")
    print(f"Dataset 1 disponible en: {path1}")

    print("\nProcesando Dataset 1...")
    process_dataset(Path(path1), "rajibdpi", all_records)

    if all_records:
        df_temp = depurar_dataframe(pd.DataFrame(all_records))
        df_temp.to_csv(CSV_PATH, index=False, encoding="utf-8")
        print(f"Progreso parcial guardado en {CSV_PATH} ({len(df_temp)} registros únicos).")

    if not all_records:
        print("¡Atención! No se encontraron imágenes con los filtros especificados.")
        return

    df_final = depurar_dataframe(pd.DataFrame(all_records))
    df_final.to_csv(CSV_PATH, index=False, encoding="utf-8")

    print("\nUnificación completada con éxito.")
    imprimir_resumen(len(all_records), df_final)
    print(f"\nDataset maestro guardado en: {CSV_PATH}")


if __name__ == "__main__":
    main()
