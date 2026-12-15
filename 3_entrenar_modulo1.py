from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utilidades_dataset import columnas_pdi, deduplicar_dataframe

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "modelos"

CSV_PDI = DATA_DIR / "dataset_con_pdi.csv"
CSV_OOF = DATA_DIR / "predicciones_oof_especie.csv"
CSV_METRICAS = DATA_DIR / "metricas_especie.csv"
FIG_MATRIZ = DATA_DIR / "matriz_confusion_especie.png"
RUTA_MODELO = MODEL_DIR / "modelo_especie.pkl"
RUTA_METADATA = MODEL_DIR / "especie_metadata.json"

N_SPLITS = 5
RANDOM_STATE = 42


def crear_directorios() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def serializar_json(valor):
    if isinstance(valor, dict):
        return {str(clave): serializar_json(contenido) for clave, contenido in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [serializar_json(contenido) for contenido in valor]
    if isinstance(valor, np.ndarray):
        return valor.tolist()
    if isinstance(valor, np.integer):
        return int(valor)
    if isinstance(valor, np.floating):
        return float(valor)
    return valor


def cargar_datos():
    if not CSV_PDI.exists():
        raise FileNotFoundError(
            f"No se encontró {CSV_PDI}. Ejecuta primero 2_extraccion_pdi.py."
        )

    df = pd.read_csv(CSV_PDI)
    df = deduplicar_dataframe(df)
    df = df.dropna(subset=["id_imagen", "cultivo"])

    features = columnas_pdi(df)
    if not features:
        raise ValueError("No se encontraron columnas pdi_feat_* en el dataset.")

    df = df.dropna(subset=features).reset_index(drop=True)

    conteo = df.groupby("cultivo")["id_imagen"].nunique()
    clases_validas = conteo[conteo >= N_SPLITS].index
    df = df[df["cultivo"].isin(clases_validas)].reset_index(drop=True)

    if df.empty:
        raise ValueError("No quedaron muestras válidas para entrenar el modelo de especie.")

    X = df[features].to_numpy(dtype=np.float32)
    y = df["cultivo"].astype(str).to_numpy()
    grupos = df["id_imagen"].astype(str).to_numpy()
    return df, features, X, y, grupos


def construir_modelos(n_componentes: int) -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
        "Logistica+PCA": Pipeline([
            ("escalador", StandardScaler()),
            ("pca", PCA(
                n_components=n_componentes,
                svd_solver="randomized",
                random_state=RANDOM_STATE,
            )),
            ("clasificador", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                n_jobs=-1,
            )),
        ]),
    }


def evaluar_modelos(modelos, X, y, grupos, cv):
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
    }

    resultados = []
    for nombre, modelo in modelos.items():
        scores = cross_validate(
            modelo,
            X,
            y,
            groups=grupos,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        exactitud = float(np.mean(scores["test_accuracy"])) * 100.0
        exactitud_de = float(np.std(scores["test_accuracy"])) * 100.0
        balanceada = float(np.mean(scores["test_balanced_accuracy"])) * 100.0
        f1_macro = float(np.mean(scores["test_f1_macro"])) * 100.0
        f1_weighted = float(np.mean(scores["test_f1_weighted"])) * 100.0

        print(
            f"  - {nombre:<22} -> Exactitud: {exactitud:6.2f}% ± {exactitud_de:4.2f}% | "
            f"Balanceada: {balanceada:6.2f}% | F1-Macro: {f1_macro:6.2f}% | "
            f"F1-Weighted: {f1_weighted:6.2f}%"
        )
        resultados.append({
            "Modelo": nombre,
            "Exactitud_%": round(exactitud, 4),
            "Exactitud_DE_%": round(exactitud_de, 4),
            "Exactitud_Balanceada_%": round(balanceada, 4),
            "F1_Macro_%": round(f1_macro, 4),
            "F1_Weighted_%": round(f1_weighted, 4),
        })

    return pd.DataFrame(resultados), modelos


def generar_oof(modelo, X, y, grupos, cv):
    probabilidades = cross_val_predict(
        modelo,
        X,
        y,
        groups=grupos,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )
    clases = np.unique(y)
    predicciones = clases[np.argmax(probabilidades, axis=1)]
    oof = pd.DataFrame({
        "especie_real": y,
        "especie_predicha": predicciones,
    })
    for indice, clase in enumerate(clases):
        oof[f"prob_{clase}"] = probabilidades[:, indice]
    return oof, clases


def graficar_matriz(y_real, y_predicha, clases, ruta: Path, titulo: str) -> None:
    matriz = confusion_matrix(y_real, y_predicha, labels=list(clases))
    figura, eje = plt.subplots(
        figsize=(max(6.0, len(clases) * 1.2), max(5.0, len(clases) * 1.0))
    )
    visual = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=list(clases))
    visual.plot(ax=eje, cmap="Blues", colorbar=False, xticks_rotation=45)
    eje.set_title(titulo, fontweight="bold")
    figura.tight_layout()
    figura.savefig(ruta, dpi=200)
    plt.close(figura)


def main():
    crear_directorios()
    print("Cargando características híbridas para el modelo de especie...")
    df, features, X, y, grupos = cargar_datos()
    print(
        f"Imágenes únicas: {len(df)} | Features: {len(features)} | "
        f"Clases: {sorted(np.unique(y).tolist())}"
    )

    n_componentes = int(min(200, len(features), max(1, len(df) - 1)))
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    modelos = construir_modelos(n_componentes)

    print("\nEvaluando modelos con StratifiedGroupKFold agrupado por id_imagen...")
    resultados, modelos = evaluar_modelos(modelos, X, y, grupos, cv)

    resultados_ordenados = resultados.sort_values(
        by=["F1_Macro_%", "Exactitud_Balanceada_%"],
        ascending=False,
    ).reset_index(drop=True)
    mejor_nombre = str(resultados_ordenados.iloc[0]["Modelo"])
    mejor_modelo = modelos[mejor_nombre]
    print(f"\nMejor modelo: {mejor_nombre}")

    print("Generando predicciones out-of-fold para el modelo de enfermedad...")
    oof, clases = generar_oof(mejor_modelo, X, y, grupos, cv)
    oof.insert(0, "id_imagen", df["id_imagen"].to_numpy())
    oof.to_csv(CSV_OOF, index=False, encoding="utf-8")

    graficar_matriz(
        y,
        oof["especie_predicha"].to_numpy(),
        clases,
        FIG_MATRIZ,
        "Matriz de confusión - Modelo de especie",
    )

    print("Entrenando el modelo final con todas las imágenes...")
    mejor_modelo.fit(X, y)
    joblib.dump(mejor_modelo, RUTA_MODELO, compress=3)

    clases_modelo = [str(c) for c in getattr(mejor_modelo, "classes_", clases)]
    mejor_fila = resultados[resultados["Modelo"] == mejor_nombre].iloc[0].to_dict()
    metadata = {
        "tipo": "especie",
        "target": "cultivo",
        "modelo": type(mejor_modelo).__name__,
        "features": features,
        "n_features": len(features),
        "clases": clases_modelo,
        "n_clases": len(clases_modelo),
        "n_muestras": int(len(df)),
        "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}, agrupado por id_imagen)",
        "metricas": mejor_fila,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "version": "1.0",
        "nota": "El objetivo es cultivo; no se usan estado_salud ni binario_salud.",
    }
    RUTA_METADATA.write_text(
        json.dumps(serializar_json(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    resultados.to_csv(CSV_METRICAS, index=False, encoding="utf-8")

    print("\nProceso completado:")
    print(f" -> Modelo:       {RUTA_MODELO}")
    print(f" -> Metadatos:    {RUTA_METADATA}")
    print(f" -> Predicciones OOF: {CSV_OOF}")
    print(f" -> Métricas:     {CSV_METRICAS}")
    print(f" -> Matriz:       {FIG_MATRIZ}")


if __name__ == "__main__":
    main()
