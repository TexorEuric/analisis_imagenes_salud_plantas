import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# =============================================================================
# CONFIGURACIÓN DE RUTAS Y EXPERIMENTO
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

CSV_V2 = DATA_DIR / "Eq1_Dataset_Vectores_Fusionadas_v2.csv"
CSV_V3 = DATA_DIR / "Eq1_Dataset_Vectores_Watershed.csv"

CSV_REPORTE_COMPARATIVA = DATA_DIR / "comparativa_validacion_v2_vs_v3.csv"
FIG_REPORTE_COMPARATIVA = DATA_DIR / "comparativa_validacion_v2_vs_v3.png"

# Opciones válidas: "clase_combinada", "estado_salud", "cultivo", "binario_salud"
COLUMNA_OBJETIVO = "clase_combinada"
N_SPLITS = 5
RANDOM_STATE = 42

COLUMNAS_CARACTERISTICAS = [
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


def construir_modelos() -> dict:
    """Define los clasificadores Random Forest y KNN con escalado previo."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5, weights="distance", metric="euclidean")),
        ]),
    }


def evaluar_dataset(
    df: pd.DataFrame,
    nombre_version: str,
    usar_grupos: bool = False,
) -> list[dict]:
    """Ejecuta validación cruzada y calcula Accuracy, F1-Macro y F1-Weighted."""
    cols_disponibles = [c for c in COLUMNAS_CARACTERISTICAS if c in df.columns]
    df_limpio = df.dropna(subset=cols_disponibles + [COLUMNA_OBJETIVO]).copy()

    # Filtrar clases con al menos N_SPLITS muestras/grupos para garantizar estratificación
    if usar_grupos and "id_imagen" in df_limpio.columns:
        conteo_por_clase = df_limpio.groupby(COLUMNA_OBJETIVO)["id_imagen"].nunique()
    else:
        conteo_por_clase = df_limpio[COLUMNA_OBJETIVO].value_counts()

    clases_validas = conteo_por_clase[conteo_por_clase >= N_SPLITS].index
    df_limpio = df_limpio[df_limpio[COLUMNA_OBJETIVO].isin(clases_validas)].reset_index(drop=True)

    X = df_limpio[cols_disponibles].values
    y = df_limpio[COLUMNA_OBJETIVO].values

    if usar_grupos and "id_imagen" in df_limpio.columns:
        groups = df_limpio["id_imagen"].values
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        esquema_cv = f"StratifiedGroupKFold (k={N_SPLITS}, agrupado por id_imagen)"
    else:
        groups = None
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        esquema_cv = f"StratifiedKFold (k={N_SPLITS})"

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
    }

    resultados = []
    modelos = construir_modelos()

    print(f"\nEvaluando {nombre_version} | Muestras: {len(df_limpio)} | Clases: {len(clases_validas)} | CV: {esquema_cv}")

    for nombre_modelo, modelo in modelos.items():
        scores = cross_validate(
            modelo,
            X,
            y,
            groups=groups,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        acc_mean = float(np.mean(scores["test_accuracy"])) * 100.0
        acc_std = float(np.std(scores["test_accuracy"])) * 100.0
        f1_mac_mean = float(np.mean(scores["test_f1_macro"])) * 100.0
        f1_wei_mean = float(np.mean(scores["test_f1_weighted"])) * 100.0

        print(
            f"  - {nombre_modelo:<15} -> "
            f"Exactitud: {acc_mean:6.2f}% ± {acc_std:4.2f}% | "
            f"F1-Macro: {f1_mac_mean:6.2f}% | F1-Weighted: {f1_wei_mean:6.2f}%"
        )

        resultados.append({
            "Version": nombre_version,
            "Clasificador": nombre_modelo,
            "Muestras": len(df_limpio),
            "Clases": len(clases_validas),
            "Esquema_CV": esquema_cv,
            "Exactitud_Media_%": round(acc_mean, 4),
            "Exactitud_DE_%": round(acc_std, 4),
            "F1_Macro_%": round(f1_mac_mean, 4),
            "F1_Weighted_%": round(f1_wei_mean, 4),
        })

    return resultados


def graficar_comparativa(df_res: pd.DataFrame, ruta_fig: Path):
    """Genera gráfica de barras comparando Exactitud (v2 vs v3) por clasificador."""
    clasificadores = df_res["Clasificador"].unique()
    versiones = df_res["Version"].unique()

    x = np.arange(len(clasificadores))
    ancho = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, ver in enumerate(versiones):
        sub = df_res[df_res["Version"] == ver].set_index("Clasificador").reindex(clasificadores)
        medias = sub["Exactitud_Media_%"].values
        desv = sub["Exactitud_DE_%"].values
        desplazamiento = (i - 0.5) * ancho

        barras = ax.bar(
            x + desplazamiento,
            medias,
            width=ancho,
            yerr=desv,
            capsize=5,
            label=ver,
            edgecolor="black",
            alpha=0.9,
        )
        for barra in barras:
            h = barra.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(barra.get_x() + barra.get_width() / 2, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title(f"Comparativa de Validación Cruzada (k={N_SPLITS}): v2 vs v3\nObjetivo: {COLUMNA_OBJETIVO}", fontweight="bold")
    ax.set_ylabel("Exactitud Media (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(clasificadores, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(ruta_fig, dpi=200)
    plt.close(fig)


def main():
    if not CSV_V3.exists():
        raise FileNotFoundError(f"No se encontró el dataset v3: {CSV_V3}. Ejecuta primero el Script 1.")

    df_v3 = pd.read_csv(CSV_V3)

    if CSV_V2.exists():
        df_v2 = pd.read_csv(CSV_V2)
    else:
        # Respaldo: si no existe un archivo v2 externo, agrega instancias por imagen
        print(f"Aviso: No se encontró {CSV_V2.name}. Generando agregación v2 por imagen desde v3...")
        agg_dict = {c: "mean" for c in COLUMNAS_CARACTERISTICAS if c in df_v3.columns}
        agg_dict[COLUMNA_OBJETIVO] = "first"
        df_v2 = df_v3.groupby("id_imagen", as_index=False).agg(agg_dict)

    resultados = []
    resultados.extend(evaluar_dataset(df_v2, "v2 (Regiones Fusionadas)", usar_grupos=False))
    resultados.extend(evaluar_dataset(df_v3, "v3 (Instancias Watershed)", usar_grupos=True))

    df_comparativa = pd.DataFrame(resultados)
    df_comparativa.to_csv(CSV_REPORTE_COMPARATIVA, index=False, encoding="utf-8")
    graficar_comparativa(df_comparativa, FIG_REPORTE_COMPARATIVA)

    print("\n" + "=" * 75)
    print("RESUMEN COMPARATIVO DE EXACTITUD (v2 vs v3)")
    print("=" * 75)
    pivote = df_comparativa.pivot(index="Clasificador", columns="Version", values="Exactitud_Media_%")
    pivote["Diferencia (v3 - v2)"] = pivote["v3 (Instancias Watershed)"] - pivote["v2 (Regiones Fusionadas)"]
    print(pivote.round(2).to_string())
    print("=" * 75)
    print(f"Tabla exportada en:   {CSV_REPORTE_COMPARATIVA}")
    print(f"Gráfica exportada en: {FIG_REPORTE_COMPARATIVA}")


if __name__ == "__main__":
    main()
