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

def download_datasets():
    print("Descargando dataset 1: rajibdpi/plant-disease-dataset...")
    path1 = kagglehub.dataset_download("rajibdpi/plant-disease-dataset")
    print(f"Dataset 1 descargado en: {path1}")

    print("Descargando dataset 2: samareshkumar/multipleplantdiseases...")
    path2 = kagglehub.dataset_download("samareshkumar/multipleplantdiseases")
    print(f"Dataset 2 descargado en: {path2}")

    return Path(path1), Path(path2)

def process_dataset(ds_path, dataset_name, records):
    """Explora recursivamente o por estructura de carpetas el dataset y extrae imágenes de Papas, Tomates, Arroz y Maíz."""
    valid_extensions = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    
    # Buscar carpetas que coincidan con nuestros cultivos de interés
    for root, dirs, files in os.walk(ds_path):
        root_path = Path(root)
        parts = [p.lower() for p in root_path.parts]
        
        # Identificar si alguna parte de la ruta contiene nuestro cultivo objetivo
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
            
        # Identificar enfermedad / estado de salud a partir del nombre de la carpeta actual o inmediata
        folder_name = root_path.name
        health_status = clean_label(folder_name)
        
        # Si la carpeta es exactamente el nombre del cultivo, buscamos en subcarpetas (enfermedades)
        if folder_name.lower() in CROP_MAPPING:
            continue

        images = [f for f in files if Path(f).suffix in valid_extensions]
        if not images:
            continue

        print(f"[{dataset_name}] Cultivo: {matched_crop} | Salud: {health_status} | Imágenes encontradas: {len(images)}")

        for img_name in images:
            src_img_path = root_path / img_name
            
            # Generar nombre único para evitar colisiones
            unique_id = f"{dataset_name}_{matched_crop}_{health_status}_{img_name}"
            dest_folder = UNIFIED_DIR / matched_crop / health_status
            dest_folder.mkdir(parents=True, exist_ok=True)
            
            dest_img_path = dest_folder / img_name
            
            # Copiar imagen si no existe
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
    
    path1, path2 = download_datasets()
    
    records = []
    print("\nProcesando Dataset 1...")
    process_dataset(path1, "rajibdpi", records)
    
    print("\nProcesando Dataset 2...")
    process_dataset(path2, "samareshkumar", records)
    
    if not records:
        print("¡Atención! No se encontraron imágenes con los filtros especificados. Verifique la estructura de los datasets descargados.")
        return

    df = pd.DataFrame(records)
    csv_path = DATA_DIR / "dataset_unificado.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    
    print(f"\nUnificación completada con éxito.")
    print(f"Total de imágenes unificadas: {len(df)}")
    print(f"Dataset guardado en: {csv_path}")
    print("\nDistribución por cultivo:")
    print(df["cultivo"].value_counts())

if __name__ == "__main__":
    main()
