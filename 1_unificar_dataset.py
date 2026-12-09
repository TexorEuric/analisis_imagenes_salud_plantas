import os
import shutil
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import kagglehub

# Definición de rutas base
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UNIFIED_DIR = DATA_DIR / "unificado"
CSV_PATH = DATA_DIR / "dataset_unificado.csv"

# Mapeo de cultivos (Clase 1) del inglés al español
CROP_MAPPING = {
    "potato": "Papa",
    "potatoes": "Papa",
    "tomato": "Tomate",
    "tomatoes": "Tomate",
    "rice": "Arroz",
    "corn": "Maíz",
    "maize": "Maíz"
}

# Mapeo común de enfermedades / estado de salud (Clase 2) al español
DISEASE_MAPPING = {
    "healthy": "Sano",
    "health": "Sano",
    "early_blight": "Tizón_temprano",
    "early blight": "Tizón_temprano",
    "late_blight": "Tizón_tardio",
    "late blight": "Tizón_tardio",
    "bacterial_spot": "Mancha_bacteriana",
    "bacterial spot": "Mancha_bacteriana",
    "leaf_mold": "Moho_de_la_hoja",
    "septoria_leaf_spot": "Mancha_septoria",
    "spider_mites": "Acaraos_araña_roja",
    "target_spot": "Mancha_objetivo",
    "yellow_leaf_curl_virus": "Virus_rizamiento_amarillo",
    "mosaic_virus": "Virus_del_mosaico",
    "brown_spot": "Mancha_marrón",
    "blast": "Blast_arroz",
    "tungro": "Tungro",
    "common_rust": "Roya_común",
    "northern_leaf_blight": "Tizón_norte_de_la_hoja",
    "gray_leaf_spot": "Mancha_gris_de_la_hoja"
}

def clean_label(name):
    """Limpia y estandariza nombres de carpetas a etiquetas legibles."""
    name_clean = name.strip().lower().replace("-", "_").replace(" ", "_")
    return DISEASE_MAPPING.get(name_clean, name_clean.capitalize())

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
        health_status = clean_label(folder_name)
        
        if folder_name.lower() in CROP_MAPPING:
            continue

        images = [f for f in files if Path(f).suffix in valid_extensions]
        if not images:
            continue

        print(f"[{dataset_name}] Cultivo: {matched_crop} | Salud: {health_status} | Imágenes encontradas: {len(images)}")

        for img_name in images:
            src_img_path = root_path / img_name
            
            unique_id = f"{dataset_name}_{matched_crop}_{health_status}_{img_name}"
            dest_folder = UNIFIED_DIR / matched_crop / health_status
            dest_folder.mkdir(parents=True, exist_ok=True)
            
            dest_img_path = dest_folder / img_name
            
            if not dest_img_path.exists():
                shutil.copy2(src_img_path, dest_img_path)
                
            is_healthy = 1 if "sano" in health_status.lower() or "healthy" in health_status.lower() else 0

            records.append({
                "id_imagen": unique_id,
                "dataset_origen": dataset_name,
                "ruta_original": str(src_img_path),
                "ruta_unificada": str(dest_img_path),
                "cultivo": matched_crop,
                "estado_salud": health_status,
                "binario_salud": is_healthy
            })

def main():
    UNIFIED_DIR.mkdir(parents=True, exist_ok=True)
    all_records = []

    # ================= PHASE 1: Dataset 1 =================
    print("Verificando / Descargando Dataset 1: rajibdpi/plant-disease-dataset...")
    path1 = kagglehub.dataset_download("rajibdpi/plant-disease-dataset")
    print(f"Dataset 1 disponible en: {path1}")

    print("\nProcesando Dataset 1...")
    process_dataset(Path(path1), "rajibdpi", all_records)

    if all_records:
        df_temp = pd.DataFrame(all_records)
        df_temp.to_csv(CSV_PATH, index=False, encoding="utf-8")
        print(f"Progreso parcial guardado en {CSV_PATH} ({len(df_temp)} registros).")

    print("\n" + "="*50)
    print("¡FASE 1 COMPLETADA!")
    print("El Dataset 1 ha sido procesado. Libera espacio si es necesario.")
    print("="*50)
    input("Presiona [ENTER] para continuar con el Dataset 2...")

    # ================= PHASE 2: Dataset 2 =================
    print("\nVerificando / Descargando Dataset 2: samareshkumar/multipleplantdiseases...")
    path2 = kagglehub.dataset_download("samareshkumar/multipleplantdiseases")
    print(f"Dataset 2 disponible en: {path2}")

    print("\nProcesando Dataset 2...")
    dataset2_records = []
    process_dataset(Path(path2), "samareshkumar", dataset2_records)
    
    all_records.extend(dataset2_records)

    if not all_records:
        print("¡Atención! No se encontraron imágenes con los filtros especificados.")
        return

    df_final = pd.DataFrame(all_records)
    df_final.to_csv(CSV_PATH, index=False, encoding="utf-8")
    
    print(f"\nUnificación completada con éxito.")
    print(f"Total de imágenes unificadas totales: {len(df_final)}")
    print(f"Dataset maestro guardado en: {CSV_PATH}")
    print("\nDistribución por cultivo:")
    print(df_final["cultivo"].value_counts())

if __name__ == "__main__":
    main()
