"""Fase 1: Carga, cruce, limpieza, ingeniería de variables y particiones de presión."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    DATA_ENAHO100,
    DATA_SUMARIA,
    FIGURES_DIR,
    MERGE_KEYS,
    OUTPUTS_DIR,
    TARGET_COL,
    VARIABLE_DICT,
)


def load_and_merge_puno() -> pd.DataFrame:
    """Carga Sumaria y Enaho01-100, filtra Puno (UBIGEO '21*') y cruza por llave del hogar."""
    dtype_key = {k: str for k in MERGE_KEYS + ["UBIGEO"]}

    sumaria = pd.read_csv(DATA_SUMARIA, encoding="latin-1", dtype=dtype_key, low_memory=False)
    enaho100 = pd.read_csv(DATA_ENAHO100, encoding="latin-1", dtype=dtype_key, low_memory=False)

    sum_puno = sumaria[sumaria["UBIGEO"].astype(str).str.zfill(6).str.startswith("21")].copy()
    e100_puno = enaho100[enaho100["UBIGEO"].astype(str).str.zfill(6).str.startswith("21")].copy()

    df = pd.merge(sum_puno, e100_puno, on=MERGE_KEYS, how="inner", suffixes=("", "_e100"))
    return df


def build_features_and_clean(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Construye la variable objetivo, las 62 predictoras, imputa faltantes y documenta limpieza."""
    df = df_raw.copy()

    # Variable objetivo: Gasto total per cápita mensual del hogar
    df[TARGET_COL] = (pd.to_numeric(df["GASHOG2D"], errors="coerce") /
                      pd.to_numeric(df["MIEPERHO"], errors="coerce")) / 12.0
    df = df.dropna(subset=[TARGET_COL]).copy()
    df = df[df["MIEPERHO"] > 0].copy()

    # Variables derivadas de demografía, hacinamiento y estructura del gasto (proporciones)
    mie = pd.to_numeric(df["MIEPERHO"], errors="coerce").clip(lower=1)
    perc = pd.to_numeric(df["PERCEPHO"], errors="coerce").fillna(0)
    df["RATIO_DEP"] = 1.0 - (perc / mie)

    dorm = pd.to_numeric(df["P104A"].astype(str).str.strip(), errors="coerce").fillna(1).clip(lower=1)
    df["HACINAMIENTO"] = mie / dorm

    gashog = pd.to_numeric(df["GASHOG2D"], errors="coerce").clip(lower=1e-6)
    share_map = {
        "PCT_ALIM": "GRU11HD",
        "PCT_VEST": "GRU21HD",
        "PCT_VIV": "GRU31HD",
        "PCT_MUEB": "GRU41HD",
        "PCT_SALUD": "GRU51HD",
        "PCT_TRANSP": "GRU61HD",
        "PCT_ESPARC": "GRU71HD",
        "PCT_OTROS": "GRU81HD",
    }
    for new_col, src_col in share_map.items():
        df[new_col] = pd.to_numeric(df[src_col], errors="coerce").fillna(0.0) / gashog

    feature_cols = list(VARIABLE_DICT.keys())
    clean_df = pd.DataFrame(index=df.index)
    clean_df[TARGET_COL] = df[TARGET_COL].astype(float)

    imputation_log = []
    for col in feature_cols:
        s = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")
        n_missing = int(s.isna().sum())
        if n_missing > 0:
            vtype = VARIABLE_DICT[col][2]
            if vtype == "cont":
                fill_val = float(s.median())
                strategy = "mediana"
            else:
                fill_val = float(s.mode().iloc[0])
                strategy = "moda"
            s = s.fillna(fill_val)
            imputation_log.append({
                "variable": col,
                "n_faltantes": n_missing,
                "pct_faltantes": round(100.0 * n_missing / len(df), 2),
                "estrategia": strategy,
                "valor_imputado": round(fill_val, 4),
            })
        clean_df[col] = s.astype(float)

    # Ordenar de mayor a menor según gasto_pc
    clean_df = clean_df.sort_values(by=TARGET_COL, ascending=False).reset_index(drop=True)

    stats = {
        "n_total_puno": int(len(clean_df)),
        "n_features": len(feature_cols),
        "gasto_pc_mean": float(clean_df[TARGET_COL].mean()),
        "gasto_pc_median": float(clean_df[TARGET_COL].median()),
        "gasto_pc_std": float(clean_df[TARGET_COL].std()),
        "gasto_pc_min": float(clean_df[TARGET_COL].min()),
        "gasto_pc_max": float(clean_df[TARGET_COL].max()),
        "imputation_log": imputation_log,
    }
    return clean_df, stats


def create_pressure_partitions(df_sorted: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Genera las particiones B2C (Top 50%), W2C (Bottom 50%), B4C (Top 25%) y W4C (Bottom 25%)."""
    n = len(df_sorted)
    n50 = n // 2
    n25 = n // 4

    partitions = {
        "B2C": df_sorted.iloc[:n50].copy(),
        "W2C": df_sorted.iloc[n - n50:].copy(),
        "B4C": df_sorted.iloc[:n25].copy(),
        "W4C": df_sorted.iloc[n - n25:].copy(),
    }
    return partitions


def plot_partitions(df_sorted: pd.DataFrame, partitions: dict[str, pd.DataFrame]) -> None:
    """Genera figura 300 DPI con la distribución del gasto per cápita y las particiones de presión."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    # Panel A: Ranking de gasto_pc con zonas B4C, B2C, W2C, W4C
    ranks = np.arange(1, len(df_sorted) + 1)
    y = df_sorted[TARGET_COL].values
    n = len(df_sorted)
    n25 = n // 4
    n50 = n // 2

    axes[0].plot(ranks, y, color="#1f4e79", linewidth=2.0, label="Hogares ordenados")
    axes[0].axvspan(1, n25, color="#2ca02c", alpha=0.22, label=f"B4C: Top 25% (n={len(partitions['B4C'])})")
    axes[0].axvspan(n25, n50, color="#6baed6", alpha=0.20, label=f"B2C resto (Top 50% total n={len(partitions['B2C'])})")
    axes[0].axvspan(n - n50, n - n25, color="#fdae6b", alpha=0.22, label=f"W2C resto (Bottom 50% total n={len(partitions['W2C'])})")
    axes[0].axvspan(n - n25, n, color="#d62728", alpha=0.22, label=f"W4C: Bottom 25% (n={len(partitions['W4C'])})")
    axes[0].set_title("Ranking del Gasto Per Cápita Mensual (Puno, ENAHO 2024)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Posición del hogar (mayor a menor gasto)", fontsize=10)
    axes[0].set_ylabel("Gasto per cápita mensual (S/)", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)

    # Panel B: Boxplot comparativo de los 4 niveles de presión
    order = ["B4C", "B2C", "W2C", "W4C"]
    palette = {"B4C": "#2ca02c", "B2C": "#3182bd", "W2C": "#fd8d3c", "W4C": "#d62728"}
    box_df = pd.concat([
        partitions[k][[TARGET_COL]].assign(Particion=k) for k in order
    ], ignore_index=True)

    sns.boxplot(data=box_df, x="Particion", y=TARGET_COL, hue="Particion",
                order=order, palette=palette, legend=False, ax=axes[1], showfliers=True,
                flierprops={"marker": "o", "markersize": 3, "alpha": 0.4})
    axes[1].set_title("Distribución de Gasto Per Cápita por Nivel de Presión", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Subconjunto / Nivel de Presión", fontsize=10)
    axes[1].set_ylabel("Gasto per cápita mensual (S/)", fontsize=10)

    for i, k in enumerate(order):
        med = partitions[k][TARGET_COL].median()
        axes[1].text(i, med + 80, f"Med: S/ {med:.0f}", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold", color="#222222")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_particiones_presion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase1() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Ejecuta toda la Fase 1 y guarda los artefactos tabulares y gráficos."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_and_merge_puno()
    df_clean, stats = build_features_and_clean(df_raw)
    partitions = create_pressure_partitions(df_clean)

    df_clean.to_csv(OUTPUTS_DIR / "puno_enaho2024_clean.csv", index=False)

    # Guardar diccionario de variables
    dict_rows = [
        {"variable": k, "bloque": v[0], "descripcion": v[1], "tipo": v[2]}
        for k, v in VARIABLE_DICT.items()
    ]
    pd.DataFrame(dict_rows).to_csv(OUTPUTS_DIR / "diccionario_variables.csv", index=False)

    # Resumen de particiones
    part_rows = []
    for k, pdf in partitions.items():
        part_rows.append({
            "particion": k,
            "n": len(pdf),
            "media": round(float(pdf[TARGET_COL].mean()), 2),
            "mediana": round(float(pdf[TARGET_COL].median()), 2),
            "std": round(float(pdf[TARGET_COL].std()), 2),
            "min": round(float(pdf[TARGET_COL].min()), 2),
            "max": round(float(pdf[TARGET_COL].max()), 2),
        })
    stats["particiones"] = part_rows
    pd.DataFrame(part_rows).to_csv(OUTPUTS_DIR / "resumen_particiones.csv", index=False)

    plot_partitions(df_clean, partitions)
    return df_clean, partitions, stats


if __name__ == "__main__":
    _, _, s = run_phase1()
    print("Fase 1 OK:", s["n_total_puno"], "hogares,", s["n_features"], "variables")
    print("Imputaciones:", len(s["imputation_log"]))
    for p in s["particiones"]:
        print(p)
