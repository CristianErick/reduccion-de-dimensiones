"""Fase 1: Carga, cruce, limpieza, ingeniería de variables y particiones de presión."""

import numpy as np
import pandas as pd

from config import (
    DATA_ENAHO100,
    DATA_SUMARIA,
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


def run_phase1() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Construye la base de Puno y guarda el diccionario y las particiones."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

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

    return df_clean, partitions, stats


if __name__ == "__main__":
    _, _, s = run_phase1()
    print("Fase 1 OK:", s["n_total_puno"], "hogares,", s["n_features"], "variables")
    print("Imputaciones:", len(s["imputation_log"]))
    for p in s["particiones"]:
        print(p)
