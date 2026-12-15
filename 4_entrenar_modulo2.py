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

from utilidades_enfermedad import (
    FEATURES_AGREGADAS,
    agregar_dataframe_v3,
    construir_matriz_con_especie,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "modelos"

CSV_V3 = DATA_DIR / "Eq1_Dataset_Vectores_Watershed.csv"
CSV_OOF_ESPECIE = DATA_DIR / "predicciones_oof_especie.csv"
CSV_METRICAS = DATA_DIR / "metricas_enfermedad.csv"
CSV_OOF_ENFERMEDAD = DATA_DIR / "predicciones_oof_enfermedad.csv"
FIG_MATRIZ = DATA_DIR / "matriz_confusion_enfermedad.png"
META_ESPECIE = MODEL_DIR / "especie_metadata.json"
RUTA_MODELO = MODEL_DIR / "modelo_enfermedad.pkl"
RUTA_METADATA = MODEL_DIR / "enfermedad_metadata.json"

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


def obtener_clases_especie(df: pd.DataFrame) -> list[str]:
    if META_ESPECIE.exists():
        metadata = json.loads(META_ESPECIE.read_text(encoding="utf-8"))
        clases = [str(c) for c in metadata.get("clases", [])]
    else:
        clases = []

    for clase in sorted(df["especie_predicha"].astype(str).unique()):
        if clase not in clases:
            clases.append(clase)

    return clases


def cargar_datos():
    if not CSV_V3.exists():
        raise FileNotFoundError(
            f"No se encontró {CSV_V3}. Ejecuta primero 02_extraccion_caracteristicas_watershed.py."
        )
    if not CSV_OOF_ESPECIE.exists():
        raise FileNotFoundError(
            f"No se encontró {CSV_OOF_ESPECIE}. Ejecuta primero 3_entrenar_modulo1.py."
        )

    df_v3 = pd.read_csv(CSV_V3)
    df_imagen = agregar_dataframe_v3(df_v3)

    df_oof = pd.read_csv(CSV_OOF_ESPECIE)
    df_oof = df_oof.drop_duplicates(subset=["id_imagen"], keep="first")
    df = df_imagen.merge(
        df_oof[["id_imagen", "especie_predicha"]],
        on="id_imagen",
        how="inner",
    )
    df = df.dropna(subset=["id_imagen", "cultivo", "estado_salud", "especie_predicha"])
    df = df.drop_duplicates(subset=["id_imagen"], keep="first").reset_index(drop=True)

    conteo = df.groupby("estado_salud")["id_imagen"].nunique()
    clases_validas = conteo[conteo >= N_SPLITS].index
    df = df[df["estado_salud"].isin(clases_validas)].reset_index(drop=True)

    if df.empty:
        raise ValueError("No quedaron muestras válidas para entrenar el modelo de enfermedad.")

    columnas_base = list(FEATURES_AGREGADAS)
    faltantes = [c for c in columnas_base if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas de enfermedad en el dataset: {faltantes}")

    clases_especie = obtener_clases_especie(df)
    X_predicha = construir_matriz_con_especie(
        df,
        columnas_base,
        clases_especie,
        columna_especie="especie_predicha",
    )

    X_real = None
    if df["cultivo"].astype(str).isin(clases_especie).all():
        X_real = construir_matriz_con_especie(
            df,
            columnas_base,
            clases_especie,
            columna_especie="cultivo",
        )

    y = df["estado_salud"].astype(str).to_numpy()
    grupos = df["id_imagen"].astype(str).to_numpy()
    features = columnas_base + [f"especie_{clase}" for clase in clases_especie]

    enfermedades_validas = {
        str(cultivo): sorted(map(str, enfermedades.unique().tolist()))
        for cultivo, enfermedades in df.groupby("cultivo")["estado_salud"]
    }

    return (
        df,
        features,
        columnas_base,
        clases_especie,
        X_predicha,
        X_real,
        y,
        grupos,
        enfermedades_validas,
    )


def construir_modelos() -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
        "Logistica": Pipeline([
            ("escalador", StandardScaler()),
            ("clasificador", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                n_jobs=-1,
            )),
        ]),
    }


def evaluar_modelos(modelos, X, y, grupos, cv, variante: str):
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
            f"  - {nombre:<22} [{variante}] -> Exactitud: {exactitud:6.2f}% ± {exactitud_de:4.2f}% | "
            f"Balanceada: {balanceada:6.2f}% | F1-Macro: {f1_macro:6.2f}% | "
            f"F1-Weighted: {f1_weighted:6.2f}%"
        )
        resultados.append({
            "Variante": variante,
            "Modelo": nombre,
            "Exactitud_%": round(exactitud, 4),
            "Exactitud_DE_%": round(exactitud_de, 4),
            "Exactitud_Balanceada_%": round(balanceada, 4),
            "F1_Macro_%": round(f1_macro, 4),
            "F1_Weighted_%": round(f1_weighted, 4),
        })

    return pd.DataFrame(resultados)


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
        "enfermedad_real": y,
        "enfermedad_predicha": predicciones,
    })
    for indice, clase in enumerate(clases):
        oof[f"prob_{clase}"] = probabilidades[:, indice]
    return oof, clases


def graficar_matriz(y_real, y_predicha, clases, ruta: Path, titulo: str) -> None:
    matriz = confusion_matrix(y_real, y_predicha, labels=list(clases))
    figura, eje = plt.subplots(
        figsize=(max(8.0, len(clases) * 0.9), max(6.0, len(clases) * 0.8))
    )
    visual = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=list(clases))
    visual.plot(ax=eje, cmap="Blues", colorbar=False, xticks_rotation=45)
    eje.tick_params(axis="x", labelsize=7)
    eje.tick_params(axis="y", labelsize=7)
    eje.set_title(titulo, fontweight="bold")
    figura.tight_layout()
    figura.savefig(ruta, dpi=200)
    plt.close(figura)


def main():
    crear_directorios()
    print("Cargando instancias Watershed v3 y predicciones de especie OOF...")
    (
        df,
        features,
        columnas_base,
        clases_especie,
        X_predicha,
        X_real,
        y,
        grupos,
        enfermedades_validas,
    ) = cargar_datos()

    print(
        f"Imágenes únicas: {len(df)} | Features enfermedad: {len(columnas_base)} | "
        f"Especies: {clases_especie} | Enfermedades: {sorted(np.unique(y).tolist())}"
    )

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    modelos = construir_modelos()

    print("\nEvaluando modelos con la especie predicha (OOF) como feature...")
    resultados = evaluar_modelos(
        modelos,
        X_predicha,
        y,
        grupos,
        cv,
        variante="Especie predicha (OOF)",
    )

    resultados_ordenados = resultados.sort_values(
        by=["F1_Macro_%", "Exactitud_Balanceada_%"],
        ascending=False,
    ).reset_index(drop=True)
    mejor_nombre = str(resultados_ordenados.iloc[0]["Modelo"])
    mejor_modelo = modelos[mejor_nombre]
    print(f"\nMejor modelo: {mejor_nombre}")

    fila_referencia = None
    if X_real is not None:
        print("\nEvaluando el mismo modelo con la especie real solo como referencia...")
        referencia = evaluar_modelos(
            {mejor_nombre: mejor_modelo},
            X_real,
            y,
            grupos,
            cv,
            variante="Especie real (referencia)",
        )
        fila_referencia = referencia.iloc[0].to_dict()
        resultados = pd.concat([resultados, referencia], ignore_index=True)

    print("Generando predicciones out-of-fold del modelo de enfermedad...")
    oof, clases = generar_oof(mejor_modelo, X_predicha, y, grupos, cv)
    oof.insert(0, "id_imagen", df["id_imagen"].to_numpy())
    oof.to_csv(CSV_OOF_ENFERMEDAD, index=False, encoding="utf-8")

    graficar_matriz(
        y,
        oof["enfermedad_predicha"].to_numpy(),
        clases,
        FIG_MATRIZ,
        "Matriz de confusión - Modelo de enfermedad\n(con especie predicha OOF)",
    )

    print("Entrenando el modelo final con todas las imágenes...")
    mejor_modelo.fit(X_predicha, y)
    joblib.dump(mejor_modelo, RUTA_MODELO, compress=3)

    clases_modelo = [str(c) for c in getattr(mejor_modelo, "classes_", clases)]
    mejor_fila = resultados[
        (resultados["Modelo"] == mejor_nombre)
        & (resultados["Variante"] == "Especie predicha (OOF)")
    ].iloc[0].to_dict()

    metadata = {
        "tipo": "enfermedad",
        "target": "estado_salud",
        "usar_especie_predicha": True,
        "modelo": type(mejor_modelo).__name__,
        "features": features,
        "features_base": columnas_base,
        "feature_especie": [f"especie_{clase}" for clase in clases_especie],
        "n_features": len(features),
        "clases_especie": clases_especie,
        "clases_enfermedad": clases_modelo,
        "n_clases": len(clases_modelo),
        "enfermedades_validas_por_especie": enfermedades_validas,
        "n_muestras": int(len(df)),
        "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}, agrupado por id_imagen)",
        "metricas": mejor_fila,
        "metricas_referencia_especie_real": fila_referencia,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "version": "1.0",
        "nota": (
            "La enfermedad se entrena con las features v3 agregadas de Watershed y "
            "la especie predicha OOF como feature; no se usa el cultivo original como feature."
        ),
    }
    RUTA_METADATA.write_text(
        json.dumps(serializar_json(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    resultados.to_csv(CSV_METRICAS, index=False, encoding="utf-8")

    print("\nProceso completado:")
    print(f" -> Modelo:       {RUTA_MODELO}")
    print(f" -> Metadatos:    {RUTA_METADATA}")
    print(f" -> Predicciones OOF: {CSV_OOF_ENFERMEDAD}")
    print(f" -> Métricas:     {CSV_METRICAS}")
    print(f" -> Matriz:       {FIG_MATRIZ}")


if __name__ == "__main__":
    main()
