"""Fase 2: Discretización por cuantiles y cálculo de matrices de Información Mutua Normalizada (IMN)."""

import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import normalized_mutual_info_score

from config import N_BINS, OUTPUTS_DIR, TARGET_COL, VARIABLE_DICT


def discretize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Discretiza variables continuas (y gasto_pc) por cuantiles; mantiene variables discretas."""
    disc_df = pd.DataFrame(index=df.index)
    cont_cols = [TARGET_COL] + [k for k, v in VARIABLE_DICT.items() if v[2] == "cont"]

    for col in df.columns:
        vals = df[col].values
        if col in cont_cols:
            if np.unique(vals).size <= N_BINS:
                _, inv = np.unique(vals, return_inverse=True)
                disc_df[col] = inv
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    kbd = KBinsDiscretizer(n_bins=N_BINS, encode="ordinal", strategy="quantile")
                    disc_df[col] = kbd.fit_transform(vals.reshape(-1, 1)).ravel().astype(int)
        else:
            _, inv = np.unique(vals, return_inverse=True)
            disc_df[col] = inv

    return disc_df


def compute_nmi_matrix(disc_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula la matriz simétrica de Información Mutua Normalizada (IMN) entre todos los pares."""
    cols = list(disc_df.columns)
    n = len(cols)
    mat = np.eye(n, dtype=float)
    arrays = [disc_df[c].values for c in cols]

    for i in range(n):
        for j in range(i + 1, n):
            score = normalized_mutual_info_score(arrays[i], arrays[j], average_method="arithmetic")
            mat[i, j] = score
            mat[j, i] = score

    return pd.DataFrame(mat, index=cols, columns=cols)


def run_phase2(partitions: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Calcula y exporta una matriz de IMN por partición."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    nmi_matrices = {}

    for key, pdf in partitions.items():
        disc_df = discretize_dataframe(pdf)
        mat = compute_nmi_matrix(disc_df)
        mat.to_csv(OUTPUTS_DIR / f"imn_{key}.csv")
        nmi_matrices[key] = mat

    return nmi_matrices


if __name__ == "__main__":
    from phase1_data import run_phase1
    _, parts, _ = run_phase1()
    mats = run_phase2(parts)
    for k, m in mats.items():
        top5 = m[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False).head(5)
        print(f"IMN {k} top-5 con gasto_pc:", dict(round(top5, 4)))
