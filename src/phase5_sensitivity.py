"""Fase 5: Análisis de sensibilidad topológica y selección estructural de variables."""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

from config import FIGURES_DIR, OUTPUTS_DIR, TARGET_COL, VARIABLE_DICT


def compute_topological_metrics(msts: dict[str, nx.Graph]) -> pd.DataFrame:
    """Calcula grado, betweenness y closeness para cada variable en los 4 MST."""
    order = ["B2C", "W2C", "B4C", "W4C"]
    all_nodes = [n for n in msts["B2C"].nodes() if n != TARGET_COL]

    records = []
    for node in all_nodes:
        row = {
            "variable": node,
            "bloque": VARIABLE_DICT[node][0],
            "descripcion": VARIABLE_DICT[node][1],
        }
        degs, betws, closes, hop_dists = [], [], [], []
        n_active = 0  # presencia como nodo interno/puente (grado >= 2)

        for key in order:
            mst = msts[key]
            deg = mst.degree(node)
            betw_dict = nx.betweenness_centrality(mst, weight="weight", normalized=True)
            close_dict = nx.closeness_centrality(mst, distance="weight")
            betw = betw_dict[node]
            close = close_dict[node]
            hops = nx.shortest_path_length(mst, source=node, target=TARGET_COL)

            row[f"deg_{key}"] = deg
            row[f"betw_{key}"] = round(betw, 4)
            row[f"close_{key}"] = round(close, 4)
            row[f"hops_{key}"] = hops

            degs.append(deg)
            betws.append(betw)
            closes.append(close)
            hop_dists.append(hops)
            if deg >= 2:
                n_active += 1

        row["deg_mean"] = round(float(np.mean(degs)), 4)
        row["betw_mean"] = round(float(np.mean(betws)), 4)
        row["close_mean"] = round(float(np.mean(closes)), 4)
        row["hops_mean"] = round(float(np.mean(hop_dists)), 2)
        row["estabilidad_puente"] = round(n_active / 4.0, 2)
        # Estabilidad de grado entre particiones (1 - CV normalizado)
        deg_std = float(np.std(degs))
        row["estabilidad_grado"] = round(1.0 / (1.0 + deg_std), 4)
        records.append(row)

    df = pd.DataFrame(records)

    # Normalización min-max para índice compuesto de relevancia estructural
    for col in ["deg_mean", "betw_mean", "close_mean"]:
        cmin, cmax = df[col].min(), df[col].max()
        df[f"{col}_norm"] = (df[col] - cmin) / (cmax - cmin + 1e-12)

    # Índice compuesto: 0.35 Grado + 0.35 Intermediación + 0.15 Cercanía + 0.15 Estabilidad puente
    df["score_estructural"] = (
        0.35 * df["deg_mean_norm"]
        + 0.35 * df["betw_mean_norm"]
        + 0.15 * df["close_mean_norm"]
        + 0.15 * df["estabilidad_puente"]
    ).round(4)

    df = df.sort_values("score_estructural", ascending=False).reset_index(drop=True)
    return df


def plot_structural_stability(metrics_df: pd.DataFrame, selected_vars: list[str]) -> None:
    """Genera gráfico 300 DPI de estabilidad estructural y centralidad entre niveles de presión."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    top18 = metrics_df.head(18).copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)

    # Panel A: Grado por nivel de presión para las top 18 variables
    melt_df = top18.melt(
        id_vars=["variable"],
        value_vars=["deg_B2C", "deg_W2C", "deg_B4C", "deg_W4C"],
        var_name="Nivel",
        value_name="Grado",
    )
    melt_df["Nivel"] = melt_df["Nivel"].str.replace("deg_", "", regex=False)
    palette = {"B2C": "#3182bd", "W2C": "#fd8d3c", "B4C": "#2ca02c", "W4C": "#d62728"}

    sns.barplot(
        data=melt_df, y="variable", x="Grado", hue="Nivel",
        palette=palette, ax=axes[0], edgecolor="#222222", linewidth=0.4,
    )
    axes[0].set_title("Grado Topológico por Nivel de Presión (Top 18 Variables)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Grado en el MST (número de conexiones)", fontsize=10)
    axes[0].set_ylabel("Variable", fontsize=10)
    axes[0].legend(title="Partición", loc="lower right", fontsize=8.5)

    # Destacar variables seleccionadas en negrita
    for tick in axes[0].get_yticklabels():
        if tick.get_text() in selected_vars:
            tick.set_fontweight("bold")
            tick.set_color("#1a1a1a")

    # Panel B: Intermediación promedio vs Cercanía promedio (todas las 62 variables)
    df_plot = metrics_df.copy()
    df_plot["Seleccionada"] = np.where(
        df_plot["variable"].isin(selected_vars),
        f"Seleccionada (n={len(selected_vars)})",
        "No seleccionada",
    )
    sns.scatterplot(
        data=df_plot,
        x="close_mean",
        y="betw_mean",
        hue="Seleccionada",
        size="deg_mean",
        sizes=(45, 280),
        palette={f"Seleccionada (n={len(selected_vars)})": "#d62728", "No seleccionada": "#9ecae1"},
        alpha=0.85,
        edgecolor="#222222",
        linewidth=0.6,
        ax=axes[1],
    )
    for _, r in df_plot[df_plot["variable"].isin(selected_vars)].iterrows():
        dx, dy = 0.004, 0.008
        if r["variable"] == "P101":
            dy = -0.014
        elif r["variable"] == "ESTRSOCIAL":
            dx = -0.018
            dy = 0.010
        axes[1].text(
            r["close_mean"] + dx,
            r["betw_mean"] + dy,
            r["variable"],
            fontsize=7.2,
            fontweight="bold",
            color="#222222",
        )
    axes[1].set_xlim(df_plot["close_mean"].min() - 0.01, df_plot["close_mean"].max() + 0.028)
    axes[1].set_ylim(-0.02, df_plot["betw_mean"].max() + 0.035)
    axes[1].set_title("Centralidad de Cercanía vs. Intermediación Media (4 MST)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Centralidad de cercanía media", fontsize=10)
    axes[1].set_ylabel("Centralidad de intermediación media", fontsize=10)
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_estabilidad_estructural.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase5(msts: dict[str, nx.Graph], n_select: int = 14) -> tuple[pd.DataFrame, list[str]]:
    """Ejecuta la Fase 5, exporta métricas topológicas y selecciona las n_select variables clave."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = compute_topological_metrics(msts)
    selected_vars = metrics_df.head(n_select)["variable"].tolist()

    metrics_df.to_csv(OUTPUTS_DIR / "metricas_topologicas_4mst.csv", index=False)
    metrics_df.head(n_select).to_csv(OUTPUTS_DIR / "variables_seleccionadas.csv", index=False)

    plot_structural_stability(metrics_df, selected_vars)
    return metrics_df, selected_vars


if __name__ == "__main__":
    from phase1_data import run_phase1
    from phase2_nmi import run_phase2
    from phase3_4_mst import run_phase3_4

    _, parts, _ = run_phase1()
    mats = run_phase2(parts)
    _, msts, _ = run_phase3_4(mats)
    mdf, sel = run_phase5(msts, n_select=14)
    print("Seleccionadas (14):", sel)
    print(mdf.head(14)[["variable", "bloque", "deg_mean", "betw_mean", "close_mean", "estabilidad_puente", "score_estructural"]])
