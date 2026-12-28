"""Fase 2: Discretización por cuantiles y cálculo de matrices de Información Mutua Normalizada (IMN)."""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import normalized_mutual_info_score

from config import FIGURES_DIR, N_BINS, OUTPUTS_DIR, TARGET_COL, VARIABLE_DICT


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


def plot_nmi_heatmaps(nmi_matrices: dict[str, pd.DataFrame]) -> None:
    """Genera mapas de calor 300 DPI de las submatrices más relevantes (Top 16 por IMN con gasto_pc)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    order = ["B2C", "W2C", "B4C", "W4C"]
    titles = {
        "B2C": "B2C (Top 50% Gasto)",
        "W2C": "W2C (Bottom 50% Gasto)",
        "B4C": "B4C (Top 25% Gasto)",
        "W4C": "W4C (Bottom 25% Gasto)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=300)
    for ax, key in zip(axes.ravel(), order):
        mat = nmi_matrices[key]
        # Seleccionar gasto_pc + top 15 variables con mayor IMN respecto a gasto_pc
        top_vars = (
            mat[TARGET_COL]
            .drop(TARGET_COL)
            .sort_values(ascending=False)
            .head(15)
            .index.tolist()
        )
        sub_cols = [TARGET_COL] + top_vars
        sub_mat = mat.loc[sub_cols, sub_cols]

        sns.heatmap(
            sub_mat,
            ax=ax,
            cmap="YlGnBu",
            vmin=0.0,
            vmax=0.65,
            annot=True,
            fmt=".2f",
            annot_kws={"size": 6.5},
            linewidths=0.4,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(f"Submatriz IMN — {titles[key]}", fontsize=11, fontweight="bold", pad=8)
        ax.tick_params(axis="x", labelsize=7.5, rotation=45)
        ax.tick_params(axis="y", labelsize=7.5, rotation=0)

    fig.suptitle(
        "Información Mutua Normalizada (IMN): Top 15 Variables Asociadas a gasto_pc por Nivel de Presión",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(FIGURES_DIR / "fig2_heatmaps_imn.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase2(partitions: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Ejecuta la Fase 2 sobre las 4 particiones y exporta matrices IMN y heatmaps."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    nmi_matrices = {}

    for key, pdf in partitions.items():
        disc_df = discretize_dataframe(pdf)
        mat = compute_nmi_matrix(disc_df)
        mat.to_csv(OUTPUTS_DIR / f"imn_{key}.csv")
        nmi_matrices[key] = mat

    plot_nmi_heatmaps(nmi_matrices)
    return nmi_matrices


if __name__ == "__main__":
    from phase1_data import run_phase1
    _, parts, _ = run_phase1()
    mats = run_phase2(parts)
    for k, m in mats.items():
        top5 = m[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False).head(5)
        print(f"IMN {k} top-5 con gasto_pc:", dict(round(top5, 4)))
