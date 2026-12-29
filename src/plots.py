"""Generación centralizada de los 17 gráficos académicos a 300 DPI en figuras/."""

from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from config import FIGURES_DIR, RANDOM_STATE, TARGET_COL, VARIABLE_DICT

# Paleta consistente del proyecto
COL_EST = "#1d4ed8"       # Azul marino / cian: Estudiante
COL_EST_LIGHT = "#0891b2"
COL_DOC = "#d97706"       # Ámbar / naranja: Docente
COL_DOC_DARK = "#c2410c"
COL_CONS = "#059669"      # Esmeralda: Consenso / B4C
COL_UNION = "#7c3aed"     # Violeta: Unión
COL_OBJ = "#dc2626"       # Rojo / dorado: gasto_pc / W4C / outliers
COL_GOLD = "#fbbf24"
COL_W2C = "#f97316"
COL_B2C = "#2563eb"

BLOCK_COLORS = {
    "Objetivo": "#dc2626",
    "Demografía": "#2563eb",
    "Geografía": "#0891b2",
    "Vivienda": "#059669",
    "Servicios": "#d97706",
    "Equipamiento/TIC": "#7c3aed",
    "NBI": "#854d0e",
    "Ingresos/Gasto": "#db2777",
}


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
    })


def _save(fig, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


# 1. Distribución gasto_pc + boxplot + outlier S/ 6,766.43
def plot_fig01(df_clean: pd.DataFrame, partitions: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)
    y = df_clean[TARGET_COL].values
    med, mean = float(np.median(y)), float(np.mean(y))
    ymax_val = float(np.max(y))

    sns.histplot(y, bins=45, kde=True, color=COL_EST, alpha=0.45, edgecolor="#0f172a", linewidth=0.4, ax=axes[0])
    axes[0].axvline(med, color=COL_CONS, linestyle="--", linewidth=1.8, label=f"Mediana: S/ {med:,.2f}")
    axes[0].axvline(mean, color=COL_DOC, linestyle="-.", linewidth=1.8, label=f"Media: S/ {mean:,.2f}")
    axes[0].annotate(
        f"Valor atípico máx.\nS/ {ymax_val:,.2f}",
        xy=(ymax_val, 1.5), xytext=(4500, 70),
        arrowprops=dict(arrowstyle="->", color=COL_OBJ, lw=1.6),
        fontsize=8.5, fontweight="bold", color=COL_OBJ,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec=COL_OBJ, lw=0.8),
    )
    axes[0].set_title("Distribución del Gasto Per Cápita Mensual (n = 1,123)")
    axes[0].set_xlabel("Gasto per cápita mensual (S/)")
    axes[0].set_ylabel("Frecuencia de hogares")
    axes[0].legend(loc="upper right", frameon=True)

    order = ["B4C", "B2C", "W2C", "W4C"]
    palette = {"B4C": COL_CONS, "B2C": COL_B2C, "W2C": COL_W2C, "W4C": COL_OBJ}
    box_df = pd.concat([partitions[k][[TARGET_COL]].assign(Particion=k) for k in order], ignore_index=True)
    sns.boxplot(
        data=box_df, x="Particion", y=TARGET_COL, hue="Particion",
        order=order, palette=palette, legend=False, ax=axes[1],
        flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.45, "markerfacecolor": COL_OBJ},
    )
    for i, k in enumerate(order):
        m_k = partitions[k][TARGET_COL].median()
        axes[1].text(i, m_k + 120, f"Med:\nS/ {m_k:,.0f}", ha="center", va="bottom",
                     fontsize=8, fontweight="bold", color="#0f172a",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    axes[1].set_title("Particiones de Presión Económica (B4C/B2C vs W2C/W4C)")
    axes[1].set_xlabel("Nivel de presión (B4C/W4C: n=280; B2C/W2C: n=561)")
    axes[1].set_ylabel("Gasto per cápita mensual (S/)")
    fig.tight_layout()
    _save(fig, "fig01_distribucion_gasto_pc.png")


# 2. Distribución de las 62 variables por bloque + excluidas por fuga
def plot_fig02() -> None:
    counts = pd.Series([v[0] for v in VARIABLE_DICT.values()]).value_counts()
    # Agrupar bloques tal como en la metodología (5 bloques)
    blk_counts = pd.Series({
        "Ingresos y Estructura del Gasto": int(counts.get("Ingresos/Gasto", 0)),
        "Servicios Básicos y Saneamiento": int(counts.get("Servicios", 0)),
        "Vivienda e Infraestructura Física": int(counts.get("Vivienda", 0)),
        "Equipamiento / TIC y NBI": int(counts.get("Equipamiento/TIC", 0) + counts.get("NBI", 0)),
        "Demografía y Geografía": int(counts.get("Demografía", 0) + counts.get("Geografía", 0)),
    }).sort_values(ascending=True)
    cols = ["#db2777", "#d97706", "#059669", "#7c3aed", "#2563eb"][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})
    bars = axes[0].barh(blk_counts.index, blk_counts.values, color=cols, edgecolor="#0f172a", linewidth=0.6)
    for b in bars:
        w = b.get_width()
        axes[0].text(w + 0.35, b.get_y() + b.get_height() / 2, f"{int(w)} vars ({w/62*100:.1f}%)",
                     va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, 20.5)
    axes[0].set_title("62 Variables Predictoras Retenidas por Bloque Temático")
    axes[0].set_xlabel("Cantidad de variables")

    axes[1].axis("off")
    axes[1].set_title("Criterio de Prevención de Fuga de Datos (Data Leakage)", pad=10)
    txt = (
        "Variables EXCLUIDAS del conjunto predictor:\n\n"
        "• GASHOG2D y GASHOG1D\n"
        "  (numerador directo del objetivo gasto_pc)\n\n"
        "• Montos GRU11HD–GRU81HD, G05HD, SG23–SG42\n"
        "  (reemplazados por proporciones PCT_*)\n\n"
        "• INGHOG1D / INGHOG2D\n"
        "  (agregados globales contables del hogar)\n\n"
        "• FACTOR07 y llaves (UBIGEO, CONGLOME, HOGAR)\n"
        "  (ponderadores y códigos administrativos)\n\n"
        "Imputación mínima (solo 3 categóricas, moda = 2.0):\n"
        "  P104B1 (1.96%), P104B2 (1.96%), P106A (17.01%)"
    )
    axes[1].text(
        0.04, 0.94, txt, va="top", ha="left", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.65", fc="#fff7ed", ec=COL_DOC, lw=1.2),
    )
    fig.tight_layout()
    _save(fig, "fig02_bloques_62_variables.png")


# 3. Heatmaps IMN de los 4 escenarios (escala fija 0-1)
def plot_fig03(nmi_matrices: dict[str, pd.DataFrame]) -> None:
    order = ["B2C", "W2C", "B4C", "W4C"]
    titles = {
        "B2C": "B2C (Top 50% Mayor Gasto · n=561)",
        "W2C": "W2C (Bottom 50% Menor Gasto · n=561)",
        "B4C": "B4C (Top 25% Mayor Gasto · n=280)",
        "W4C": "W4C (Bottom 25% Menor Gasto · n=280)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.5), dpi=300)
    for ax, key in zip(axes.ravel(), order):
        mat = nmi_matrices[key]
        top_vars = mat[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False).head(14).index.tolist()
        sub = mat.loc[[TARGET_COL] + top_vars, [TARGET_COL] + top_vars]
        sns.heatmap(
            sub, ax=ax, cmap="YlGnBu", vmin=0.0, vmax=1.0,
            annot=True, fmt=".2f", annot_kws={"size": 6.2},
            linewidths=0.35, cbar_kws={"shrink": 0.8},
        )
        ax.set_title(f"Submatriz IMN — {titles[key]}")
        ax.tick_params(axis="x", labelsize=7.5, rotation=45)
        ax.tick_params(axis="y", labelsize=7.5, rotation=0)
    fig.suptitle("Matrices de Información Mutua Normalizada (IMN ∈ [0, 1]) — Top 14 con gasto_pc", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    _save(fig, "fig03_matrices_imn_4escenarios.png")


# 4. Heatmap divergente IMN_B4C - IMN_W4C
def plot_fig04(nmi_matrices: dict[str, pd.DataFrame], df_doc: pd.DataFrame) -> None:
    top18 = df_doc.head(18)["variable"].tolist()
    cols = [TARGET_COL] + top18
    diff = nmi_matrices["B4C"].loc[cols, cols] - nmi_matrices["W4C"].loc[cols, cols]

    fig, ax = plt.subplots(figsize=(11.5, 9.2), dpi=300)
    vmax = float(np.max(np.abs(diff.values)))
    sns.heatmap(
        diff, ax=ax, cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax,
        annot=True, fmt=".2f", annot_kws={"size": 7.0},
        linewidths=0.4, cbar_kws={"label": "ΔIMN = IMN(B4C) − IMN(W4C)"},
    )
    ax.set_title("Diferencia Divergente de IMN entre Extremos: B4C (Top 25%) − W4C (Bottom 25%)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    fig.tight_layout()
    _save(fig, "fig04_diferencia_imn_b4c_w4c.png")


def _repel_labels(pos: dict, min_dist: float = 0.11, n_iter: int = 110):
    keys = list(pos.keys())
    coords = np.array([pos[k] for k in keys], dtype=float)
    coords -= coords.mean(axis=0)
    sc = np.abs(coords).max()
    if sc > 0:
        coords /= sc
    lbl = coords.copy()
    lbl[:, 1] += 0.036
    for _ in range(n_iter):
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                dvec = lbl[i] - lbl[j]
                d = np.linalg.norm(dvec)
                if d < min_dist:
                    if d < 1e-6:
                        dvec = np.array([0.01, 0.01])
                        d = np.linalg.norm(dvec)
                    push = 0.5 * (min_dist - d) * (dvec / d)
                    lbl[i] += push
                    lbl[j] -= push
    return {k: lbl[i] for i, k in enumerate(keys)}, {k: coords[i] for i, k in enumerate(keys)}


# 5. Cuadrícula 2x2 de los 4 MST (Kruskal)
def plot_fig05(msts: dict[str, nx.Graph]) -> None:
    order = ["B2C", "W2C", "B4C", "W4C"]
    titles = {
        "B2C": "MST — B2C (Top 50% Gasto · W=46.9403 · Ø=18)",
        "W2C": "MST — W2C (Bottom 50% Gasto · W=45.4090 · Ø=15)",
        "B4C": "MST — B4C (Top 25% Gasto · W=46.1539 · Ø=17)",
        "W4C": "MST — W4C (Bottom 25% Gasto · W=43.5302 · Ø=13)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=300)
    for ax, key in zip(axes.ravel(), order):
        mst = msts[key]
        raw_pos = nx.spring_layout(mst, k=0.55, iterations=350, seed=RANDOM_STATE, weight="imn")
        lpos, npos = _repel_labels(raw_pos, min_dist=0.11, n_iter=110)
        degs = dict(mst.degree())
        ncols = [BLOCK_COLORS.get(mst.nodes[n].get("block", "Otro"), "#64748b") for n in mst.nodes()]
        nsizes = [430 if n == TARGET_COL else 85 + 58 * degs[n] for n in mst.nodes()]
        ewidths = [0.8 + 4.0 * mst[u][v]["imn"] for u, v in mst.edges()]

        nx.draw_networkx_edges(mst, npos, ax=ax, width=ewidths, alpha=0.55, edge_color="#475569")
        nx.draw_networkx_nodes(mst, npos, ax=ax, node_color=ncols, node_size=nsizes, edgecolors="#0f172a", linewidths=0.7, alpha=0.92)
        nx.draw_networkx_nodes(mst, npos, nodelist=[TARGET_COL], ax=ax, node_color=COL_OBJ, node_size=480, edgecolors=COL_GOLD, linewidths=2.4)

        for n in mst.nodes():
            x, y = lpos[n]
            is_t = (n == TARGET_COL)
            is_h = degs[n] >= 4
            ax.text(
                x, y, n,
                fontsize=7.3 if is_t else (6.5 if is_h else 5.8),
                fontweight="bold" if (is_t or is_h) else "normal",
                color="#991b1b" if is_t else "#0f172a",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
            )
        ax.set_title(titles[key], pad=8)
        ax.set_xlim(-1.26, 1.26)
        ax.set_ylim(-1.26, 1.26)
        ax.axis("off")

    patches = [mpatches.Patch(color=c, label=lbl) for lbl, c in BLOCK_COLORS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Árboles de Expansión Mínima (MST — Kruskal) por Nivel de Presión", fontsize=13.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.05, 1, 0.965])
    _save(fig, "fig05_mst_4escenarios.png")


# 6. Comparación B4C vs W4C aristas conservadas vs cambiadas (mismo layout base)
def plot_fig06(msts: dict[str, nx.Graph]) -> None:
    b4c, w4c = msts["B4C"], msts["W4C"]
    e_b4c = {tuple(sorted((u, v))) for u, v in b4c.edges()}
    e_w4c = {tuple(sorted((u, v))) for u, v in w4c.edges()}
    common = e_b4c & e_w4c

    # Layout compartido uniforme (sin pesos extremos) para evitar compresión en el centro
    U = nx.compose(b4c, w4c)
    raw_pos = nx.kamada_kawai_layout(U, weight=None)
    lpos, npos = _repel_labels(raw_pos, min_dist=0.11, n_iter=120)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), dpi=300)
    specs = [
        (axes[0], b4c, f"B4C (Top 25% Mayor Gasto) — {len(common)} conservadas / {len(e_b4c - common)} exclusivas", "#2563eb"),
        (axes[1], w4c, f"W4C (Bottom 25% Menor Gasto) — {len(common)} conservadas / {len(e_w4c - common)} exclusivas", "#dc2626"),
    ]
    for ax, mst, title, diff_col in specs:
        ed_comm = [e for e in mst.edges() if tuple(sorted(e)) in common]
        ed_diff = [e for e in mst.edges() if tuple(sorted(e)) not in common]
        degs = dict(mst.degree())

        nx.draw_networkx_edges(mst, npos, edgelist=ed_comm, ax=ax, width=2.6, edge_color=COL_CONS, alpha=0.88)
        nx.draw_networkx_edges(mst, npos, edgelist=ed_diff, ax=ax, width=1.6, edge_color=diff_col, style="dashed", alpha=0.72)

        nsizes = [380 if n == TARGET_COL else 70 + 48 * degs[n] for n in mst.nodes()]
        ncols = [COL_OBJ if n == TARGET_COL else ("#059669" if degs[n] >= 4 else "#94a3b8") for n in mst.nodes()]
        nx.draw_networkx_nodes(mst, npos, ax=ax, node_color=ncols, node_size=nsizes, edgecolors="#0f172a", linewidths=0.6)
        nx.draw_networkx_nodes(mst, npos, nodelist=[TARGET_COL], ax=ax, node_color=COL_OBJ, node_size=400, edgecolors=COL_GOLD, linewidths=2.2)

        for n in mst.nodes():
            if degs[n] >= 3 or n == TARGET_COL or any(n in e for e in ed_comm if TARGET_COL in e):
                x, y = lpos[n]
                ax.text(x, y, n, fontsize=6.5, fontweight="bold",
                        color="#991b1b" if n == TARGET_COL else "#0f172a",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.78))
        ax.set_title(title)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.axis("off")

    leg = [
        mpatches.Patch(color=COL_CONS, label=f"Aristas conservadas en ambos ({len(common)})"),
        mpatches.Patch(color="#2563eb", label=f"Aristas exclusivas B4C ({len(e_b4c - common)})"),
        mpatches.Patch(color="#dc2626", label=f"Aristas exclusivas W4C ({len(e_w4c - common)})"),
    ]
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Reorganización Estructural de Aristas MST entre Extremos (B4C vs W4C)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    _save(fig, "fig06_comparacion_b4c_vs_w4c_aristas.png")


# 7. Método Docente: Barras Delta_25 vs Delta_50 + Dumbbell Sum_B4C vs Sum_W4C
def plot_fig07(df_doc: pd.DataFrame) -> None:
    top14 = df_doc.head(14).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top14))
    h = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=300)
    axes[0].barh(y_pos + h / 2, top14["Delta_25"], height=h, color=COL_DOC, edgecolor="#0f172a", lw=0.5, label="|Σ_B4C − Σ_W4C| (Extremos 25%)")
    axes[0].barh(y_pos - h / 2, top14["Delta_50"], height=h, color="#fcd34d", edgecolor="#0f172a", lw=0.5, label="|Σ_B2C − Σ_W2C| (Mitades 50%)")
    for idx, r in top14.iterrows():
        axes[0].text(r["Delta_25"] + 0.04, idx + h / 2, f"{r['Delta_25']:.2f}", va="center", fontsize=7.5, fontweight="bold", color=COL_DOC_DARK)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top14["variable"], fontweight="bold")
    axes[0].set_xlim(0, top14["Delta_25"].max() + 0.48)
    axes[0].set_title("Método Docente: Top 14 por Diferencia Absoluta de Sumas IMN")
    axes[0].set_xlabel("Diferencia absoluta Δ = |Σ_Best − Σ_Worst|")
    axes[0].legend(loc="lower right", frameon=True)

    # Dumbbell Sum_B4C vs Sum_W4C
    for idx, r in top14.iterrows():
        axes[1].plot([r["Sum_W4C"], r["Sum_B4C"]], [idx, idx], color="#94a3b8", lw=2.0, zorder=1)
    axes[1].scatter(top14["Sum_B4C"], y_pos, color=COL_CONS, s=75, zorder=3, edgecolor="#0f172a", lw=0.6, label="Σ_B4C (Top 25% mayor gasto)")
    axes[1].scatter(top14["Sum_W4C"], y_pos, color=COL_OBJ, s=75, zorder=3, edgecolor="#0f172a", lw=0.6, label="Σ_W4C (Bottom 25% menor gasto)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"{r['variable']} (|Δk|={r['dk_25']})" for _, r in top14.iterrows()], fontsize=8)
    axes[1].set_title("Desplazamiento de Suma IMN: B4C vs W4C (Dumbbell)")
    axes[1].set_xlabel("Suma de fila IMN en matriz 63×63 (diagonal = 0)")
    axes[1].legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save(fig, "fig07_metodo_docente_delta.png")


# 8. Método Estudiante: Barras apiladas Grado Acumulado (Top 18 + corte Top 14) + heatmap grados
def plot_fig08(df_est: pd.DataFrame) -> None:
    top18 = df_est.head(18).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top18))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    cols_p = [("k_B2C", "#2563eb", "B2C"), ("k_W2C", "#f97316", "W2C"), ("k_B4C", "#059669", "B4C"), ("k_W4C", "#dc2626", "W4C")]
    left = np.zeros(len(top18))
    for col, c, lbl in cols_p:
        vals = top18[col].values
        axes[0].barh(y_pos, vals, left=left, color=c, edgecolor="#ffffff", lw=0.6, label=lbl)
        left += vals
    for idx, r in top18.iterrows():
        axes[0].text(r["K_total"] + 0.35, idx, f"K={r['K_total']} ({r['N_no_hoja']}/4)", va="center", fontsize=7.8, fontweight="bold")
    # Línea de corte entre top 14 y puesto 15 (en orden invertido, entre índice 3 y 4)
    axes[0].axhline(3.5, color="#0f172a", linestyle="--", lw=1.6)
    axes[0].text(24.5, 3.65, "▲ Corte Top 14 Estudiante", ha="right", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top18["variable"], fontweight="bold")
    axes[0].set_xlim(0, 28)
    axes[0].set_title("Método Estudiante: Grado Acumulado en los 4 MST (Top 18)")
    axes[0].set_xlabel("Grado acumulado K_total = k_B2C + k_W2C + k_B4C + k_W4C")
    axes[0].legend(loc="lower right", ncol=2, frameon=True)

    # Heatmap de grados [B2C, W2C, B4C, W4C] en Top 14
    hm_df = df_est.head(14).set_index("variable")[["k_B2C", "k_W2C", "k_B4C", "k_W4C"]]
    hm_df.columns = ["B2C", "W2C", "B4C", "W4C"]
    sns.heatmap(hm_df, annot=True, fmt="d", cmap="Blues", cbar=False, linewidths=0.5, ax=axes[1], annot_kws={"size": 9, "weight": "bold"})
    axes[1].set_title("Matriz de Grados por Escenario (Top 14 Estudiante)")
    axes[1].set_ylabel("")
    fig.tight_layout()
    _save(fig, "fig08_metodo_estudiante_grado.png")


# 9. Heatmap 4x4 de Jaccard entre aristas de los 4 MST
def plot_fig09(j_mst_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=300)
    sns.heatmap(
        j_mst_df.astype(float), annot=True, fmt=".4f", cmap="YlGnBu",
        vmin=0.0, vmax=1.0, linewidths=0.8, ax=ax,
        annot_kws={"size": 10.5, "weight": "bold"},
        cbar_kws={"label": "Índice de Jaccard J(E_p, E_q)"},
    )
    ax.set_title("Similitud Estructural de Aristas entre los 4 MST (Índice de Jaccard)")
    fig.tight_layout()
    _save(fig, "fig09_jaccard_mst_4x4.png")


# 10. Diagrama de Venn Docente vs Estudiante
def plot_fig10(j_methods: dict) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    c1 = mpatches.Circle((3.7, 2.85), 2.15, facecolor=COL_DOC, alpha=0.22, edgecolor=COL_DOC, linewidth=2.5)
    c2 = mpatches.Circle((6.3, 2.85), 2.15, facecolor=COL_EST, alpha=0.22, edgecolor=COL_EST, linewidth=2.5)
    ax.add_patch(c1)
    ax.add_patch(c2)

    ax.text(2.3, 5.25, f"Método Docente |Σ_B − Σ_W| (n={j_methods['n_docente']})", ha="center", fontsize=11, fontweight="bold", color=COL_DOC_DARK)
    ax.text(7.7, 5.25, f"Método Estudiante K_total (n={j_methods['n_estudiante']})", ha="center", fontsize=11, fontweight="bold", color=COL_EST)

    solo_doc = "\n".join(j_methods["solo_docente"])
    solo_est = "\n".join(j_methods["solo_estudiante"])
    inter = "\n".join(j_methods["interseccion"])

    ax.text(2.35, 2.85, solo_doc, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#7c2d12", linespacing=1.45)
    ax.text(7.65, 2.85, solo_est, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1e3a8a", linespacing=1.45)
    ax.text(5.0, 2.85, f"Común ({j_methods['n_interseccion']})\n\n{inter}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=COL_CONS,
            bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec=COL_CONS, lw=1.2))

    ax.text(
        5.0, 0.35,
        f"Índice de Jaccard J(A, B) = |A ∩ B| / |A ∪ B| = {j_methods['n_interseccion']} / {j_methods['n_union']} = {j_methods['jaccard']:.4f}  →  Enfoques complementarios (contraste vs. conectividad)",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#64748b", lw=1.0),
    )
    ax.set_title("Concordancia de Variables Seleccionadas: Método Docente vs. Método Estudiante", fontsize=12.5, fontweight="bold")
    _save(fig, "fig10_jaccard_venn_metodos.png")


# 11. Ranking de Jaccard de vecindario J_v(B4C, W4C)
def plot_fig11(j_nb_df: pd.DataFrame) -> None:
    top_stable = j_nb_df.head(14)
    # Reorganizados relevantes (J_v = 0 y grado total >= 3 o seleccionados)
    rewired = j_nb_df[j_nb_df["jaccard_vecindario"] <= 0.20].sort_values(["jaccard_vecindario", "vecinos_union"], ascending=[True, False]).head(14)
    sub = pd.concat([top_stable, rewired]).drop_duplicates("variable").sort_values(["jaccard_vecindario", "vecinos_union"], ascending=[True, True])

    colors = []
    for _, r in sub.iterrows():
        if r["en_docente_14"] and r["en_estudiante_14"]:
            colors.append(COL_CONS)
        elif r["en_estudiante_14"]:
            colors.append(COL_EST)
        elif r["en_docente_14"]:
            colors.append(COL_DOC)
        else:
            colors.append("#94a3b8")

    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)
    y_pos = np.arange(len(sub))
    ax.barh(y_pos, sub["jaccard_vecindario"], color=colors, edgecolor="#0f172a", lw=0.45)
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(r["jaccard_vecindario"] + 0.02, i, f"{r['jaccard_vecindario']:.2f} (B4C:{r['deg_B4C']}, W4C:{r['deg_W4C']})", va="center", fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["variable"], fontweight="bold", fontsize=8)
    ax.set_xlim(0, 1.24)
    ax.set_title("Estabilidad de Vecindario en el MST entre B4C y W4C — Jaccard J_v(B4C, W4C)")
    ax.set_xlabel("J_v = |N_B4C(v) ∩ N_W4C(v)| / |N_B4C(v) ∪ N_W4C(v)|  (0 = entorno totalmente reorganizado, 1 = fijo)")

    leg = [
        mpatches.Patch(color=COL_EST, label="Top 14 Estudiante"),
        mpatches.Patch(color=COL_DOC, label="Top 14 Docente"),
        mpatches.Patch(color=COL_CONS, label="Consenso (ambos)"),
        mpatches.Patch(color="#94a3b8", label="No seleccionada"),
    ]
    ax.legend(handles=leg, loc="lower right", frameon=True)
    fig.tight_layout()
    _save(fig, "fig11_jaccard_vecindario_nodos.png")


# 12. Comparativo regresión 4 conjuntos (R2 crudo, R2 log, RMSE, MdAE)
def plot_fig12(reg_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
    metrics = [
        ("R2_crudo", "R² en escala cruda (↑ mejor)", axes[0, 0]),
        ("R2_log", "R² en escala log(gasto_pc) (↑ mejor)", axes[0, 1]),
        ("RMSE_crudo", "RMSE en soles crudos S/ (↓ mejor)", axes[1, 0]),
        ("MdAE_crudo", "Error Absoluto Mediano MdAE S/ (↓ mejor)", axes[1, 1]),
    ]
    sets = reg_df["Conjunto"].unique().tolist()
    x = np.arange(len(sets))
    w = 0.36
    dt_df = reg_df[reg_df["Modelo"] == "Decision Tree Regressor"].set_index("Conjunto").loc[sets]
    mlp_df = reg_df[reg_df["Modelo"] == "MLPRegressor (ANN)"].set_index("Conjunto").loc[sets]

    for col, title, ax in metrics:
        b1 = ax.bar(x - w / 2, dt_df[col], width=w, color=COL_EST_LIGHT, edgecolor="#0f172a", lw=0.5, label="Decision Tree")
        b2 = ax.bar(x + w / 2, mlp_df[col], width=w, color=COL_DOC, edgecolor="#0f172a", lw=0.5, label="MLPRegressor (ANN)")
        fmt = "{:.4f}" if "R2" in col else "{:.0f}"
        for b in list(b1) + list(b2):
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + (0.01 if "R2" in col else 12), fmt.format(v),
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(sets, fontsize=8.5, fontweight="bold")
        ax.set_title(title)
        if "R2" in col:
            ax.set_ylim(0, max(dt_df[col].max(), mlp_df[col].max()) * 1.18)
        else:
            ax.set_ylim(0, max(dt_df[col].max(), mlp_df[col].max()) * 1.15)
        ax.legend(loc="upper right", frameon=True)

    fig.suptitle("Validación en Regresión (n_test = 225): Comparación entre Conjuntos y Escalas", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "fig12_comparativo_regresion.png")


# 13. Real vs Predicho + Residuos (escala cruda vs log)
def plot_fig13(reg_art: dict) -> None:
    y_test = reg_art["y_test"]
    y_log_test = reg_art["y_log_test"]
    # Usar Unión (26 vars) y Estudiante (14 vars) en MLPRegressor para contraste claro
    key_u = [k for k in reg_art["pred_store"] if k.startswith("Unión")][0]
    key_e = [k for k in reg_art["pred_store"] if k.startswith("Estudiante")][0]

    p_raw = reg_art["pred_store"][key_u]["mlp_raw"]
    p_log = reg_art["pred_store"][key_e]["mlp_log"]
    res_raw = y_test - p_raw
    res_log = y_log_test - p_log

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=300)
    lim_r = float(max(y_test.max(), p_raw.max())) * 1.05
    axes[0, 0].scatter(y_test, p_raw, alpha=0.65, color=COL_UNION, edgecolor="#0f172a", lw=0.4, s=34)
    axes[0, 0].plot([0, lim_r], [0, lim_r], "r--", lw=1.4, label="Identidad (y = ŷ)")
    idx_max = int(np.argmax(y_test))
    axes[0, 0].scatter([y_test[idx_max]], [p_raw[idx_max]], color=COL_OBJ, edgecolor=COL_GOLD, s=90, zorder=5, label=f"Outlier S/ {y_test[idx_max]:,.0f}")
    axes[0, 0].set_title(f"MLP {key_u}: Real vs. Predicho (Escala Cruda)")
    axes[0, 0].set_xlabel("Gasto real (S/)")
    axes[0, 0].set_ylabel("Gasto predicho (S/)")
    axes[0, 0].legend(loc="upper left", frameon=True)

    lmin, lmax = float(min(y_log_test.min(), p_log.min())) - 0.15, float(max(y_log_test.max(), p_log.max())) + 0.15
    axes[0, 1].scatter(y_log_test, p_log, alpha=0.65, color=COL_EST, edgecolor="#0f172a", lw=0.4, s=34)
    axes[0, 1].plot([lmin, lmax], [lmin, lmax], "r--", lw=1.4, label="Identidad log(y) = ŷ_log")
    axes[0, 1].scatter([y_log_test[idx_max]], [p_log[idx_max]], color=COL_OBJ, edgecolor=COL_GOLD, s=90, zorder=5, label="Outlier en escala log")
    axes[0, 1].set_title(f"MLP {key_e}: Real vs. Predicho (Escala log(gasto_pc))")
    axes[0, 1].set_xlabel("log(gasto_pc) real")
    axes[0, 1].set_ylabel("log(gasto_pc) predicho")
    axes[0, 1].legend(loc="upper left", frameon=True)

    axes[1, 0].scatter(p_raw, res_raw, alpha=0.6, color=COL_DOC, edgecolor="#0f172a", lw=0.4, s=32)
    axes[1, 0].axhline(0, color="#0f172a", lw=1.2, linestyle="--")
    axes[1, 0].annotate(f"Residuo extremo: +S/ {res_raw[idx_max]:,.0f}", xy=(p_raw[idx_max], res_raw[idx_max]),
                        xytext=(p_raw[idx_max] - 320, res_raw[idx_max] - 1100),
                        arrowprops=dict(arrowstyle="->", color=COL_OBJ), fontsize=8.2, fontweight="bold", color=COL_OBJ)
    axes[1, 0].set_title("Residuos en Soles Crudos (Sesgo Heterocedástico por Outlier)")
    axes[1, 0].set_xlabel("Valor predicho (S/)")
    axes[1, 0].set_ylabel("Residuo (y − ŷ) en S/")

    axes[1, 1].scatter(p_log, res_log, alpha=0.6, color=COL_CONS, edgecolor="#0f172a", lw=0.4, s=32)
    axes[1, 1].axhline(0, color="#0f172a", lw=1.2, linestyle="--")
    axes[1, 1].set_title("Residuos en Escala Logarítmica (Varianza Estabilizada)")
    axes[1, 1].set_xlabel("log(gasto_pc) predicho")
    axes[1, 1].set_ylabel("Residuo logarítmico")

    fig.tight_layout()
    _save(fig, "fig13_real_vs_predicho_y_residuos.png")


# 14. Sensibilidad de R2 y RMSE frente a outliers
def plot_fig14(out_df: pd.DataFrame) -> None:
    sub = out_df[out_df["Modelo"] == "MLPRegressor"].copy()
    order_sc = ["0% (Todos)", "0.4% (Sin máx. S/ 6,766)", "1% extremo", "2% extremo", "5% extremo"]
    palette = {
        "Completas (62 vars)": "#475569",
        "Unión (26 vars)": COL_UNION,
        "Estudiante (14 vars)": COL_EST,
        "Docente (14 vars)": COL_DOC,
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)
    for cname in palette:
        d = sub[sub["Conjunto"] == cname].set_index("Escenario_outliers").loc[order_sc]
        x = np.arange(len(order_sc))
        axes[0].plot(x, d["R2"], marker="o", lw=2.2, color=palette[cname], label=cname)
        axes[1].plot(x, d["RMSE"], marker="s", lw=2.2, color=palette[cname], label=cname)
        if cname == "Completas (62 vars)":
            axes[0].annotate("0.4624 → 0.6505\n(solo quitando 1 hogar)", xy=(1, d.iloc[1]["R2"]), xytext=(1.35, 0.67),
                             arrowprops=dict(arrowstyle="->", color=COL_OBJ), fontsize=8, fontweight="bold", color=COL_OBJ)
    axes[0].set_xticks(range(len(order_sc)))
    axes[0].set_xticklabels(["0%\n(n=225)", "Sin máx.\n(n=224)", "−1%\n(n=223)", "−2%\n(n=221)", "−5%\n(n=214)"], fontsize=8.5)
    axes[0].set_title("Impacto de Outliers sobre R² (MLPRegressor)")
    axes[0].set_ylabel("R² en subconjunto evaluado")
    axes[0].legend(loc="lower left", frameon=True)

    axes[1].set_xticks(range(len(order_sc)))
    axes[1].set_xticklabels(["0%\n(n=225)", "Sin máx.\n(n=224)", "−1%\n(n=223)", "−2%\n(n=221)", "−5%\n(n=214)"], fontsize=8.5)
    axes[1].set_title("Caída del RMSE (S/) al Excluir Hogares Extremos")
    axes[1].set_ylabel("RMSE (S/)")
    axes[1].legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _save(fig, "fig14_sensibilidad_r2_outliers.png")


# 15. Clasificación B2C vs W2C: Accuracy, F1, ROC-AUC
def plot_fig15(cls50_df: pd.DataFrame) -> None:
    sets = cls50_df["Conjunto"].unique().tolist()
    x = np.arange(len(sets))
    w = 0.36
    dt = cls50_df[cls50_df["Modelo"] == "Decision Tree Classifier"].set_index("Conjunto").loc[sets]
    mlp = cls50_df[cls50_df["Modelo"] == "MLPClassifier (ANN)"].set_index("Conjunto").loc[sets]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), dpi=300)
    specs = [
        ("Accuracy_pct", "Exactitud / Accuracy (%)", axes[0], "{:.1f}%"),
        ("F1", "F1-score", axes[1], "{:.3f}"),
        ("ROC_AUC", "ROC-AUC", axes[2], "{:.3f}"),
    ]
    for col, title, ax, fmt in specs:
        b1 = ax.bar(x - w / 2, dt[col], width=w, color=COL_EST_LIGHT, edgecolor="#0f172a", lw=0.5, label="Decision Tree")
        b2 = ax.bar(x + w / 2, mlp[col], width=w, color=COL_DOC, edgecolor="#0f172a", lw=0.5, label="MLPClassifier (ANN)")
        for b in list(b1) + list(b2):
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + (1.0 if col == "Accuracy_pct" else 0.015), fmt.format(v),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace(" (", "\n(") for s in sets], fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, 95 if col == "Accuracy_pct" else 1.0)
        ax.legend(loc="lower right", frameon=True)
    fig.suptitle("Clasificación Binaria Derivada B2C vs. W2C (Sobre/Bajo la Mediana, n_test = 225)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig15_clasificacion_exactitud_b2c_w2c.png")


# 16. Matrices de confusión y Curvas ROC (B2C vs W2C y B4C vs W4C)
def plot_fig16(cls50_df: pd.DataFrame, cls50_art: dict, cls25_df: pd.DataFrame, cls25_art: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)

    # Panel A: Matriz de confusión MLP Estudiante (14 vars) en B2C vs W2C
    key_e = [k for k in cls50_df["Conjunto"].unique() if k.startswith("Estudiante")][0]
    cm_e = cls50_art["cm"][(key_e, "MLPClassifier (ANN)")]
    sns.heatmap(cm_e, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Pred. W2C", "Pred. B2C"], yticklabels=["Real W2C", "Real B2C"],
                annot_kws={"size": 12, "weight": "bold"})
    acc_e = cls50_df[(cls50_df["Conjunto"] == key_e) & (cls50_df["Modelo"] == "MLPClassifier (ANN)")]["Accuracy_pct"].iloc[0]
    axes[0].set_title(f"Matriz Confusión B2C/W2C\nMLP {key_e} (Acc={acc_e:.2f}%)")

    # Panel B: Curvas ROC B2C vs W2C
    col_map = {"Completas": "#475569", "Estudiante": COL_EST, "Docente": COL_DOC, "Unión": COL_UNION}
    for sname in cls50_df["Conjunto"].unique():
        fpr, tpr, auc_v = cls50_art["roc"][(sname, "MLPClassifier (ANN)")]
        c = next(v for k, v in col_map.items() if sname.startswith(k))
        axes[1].plot(fpr, tpr, lw=2.0, color=c, label=f"MLP {sname.split(' ')[0]} (AUC={auc_v:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[1].set_title("Curvas ROC — B2C vs W2C (50%)")
    axes[1].set_xlabel("Tasa de Falsos Positivos")
    axes[1].set_ylabel("Tasa de Verdaderos Positivos")
    axes[1].legend(loc="lower right", frameon=True, fontsize=7.8)

    # Panel C: Curvas ROC B4C vs W4C (extremos 25%)
    for sname in cls25_df["Conjunto"].unique():
        fpr, tpr, auc_v = cls25_art["roc"][(sname, "MLPClassifier (ANN)")]
        c = next(v for k, v in col_map.items() if sname.startswith(k))
        axes[2].plot(fpr, tpr, lw=2.0, color=c, label=f"MLP {sname.split(' ')[0]} (AUC={auc_v:.3f})")
    axes[2].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[2].set_title("Curvas ROC — Extremos B4C vs W4C (25%)")
    axes[2].set_xlabel("Tasa de Falsos Positivos")
    axes[2].set_ylabel("Tasa de Verdaderos Positivos")
    axes[2].legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    _save(fig, "fig16_matriz_confusion_y_roc.png")


# 17. Importancia de variables (Docente vs Estudiante)
def plot_fig17(imp_doc: pd.DataFrame, imp_est: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)

    d1 = imp_doc.iloc[::-1].reset_index(drop=True)
    axes[0].barh(d1["variable"], d1["importancia"], color=COL_DOC, edgecolor="#0f172a", lw=0.5)
    for i, r in d1.iterrows():
        if r["importancia"] > 0:
            axes[0].text(r["importancia"] + 0.01, i, f"{r['importancia']*100:.1f}%", va="center", fontsize=8, fontweight="bold")
    axes[0].set_xlim(0, d1["importancia"].max() * 1.18)
    axes[0].set_title("Importancia Decision Tree — Top 14 Docente")
    axes[0].set_xlabel("Importancia relativa (reducción de impureza)")

    d2 = imp_est.iloc[::-1].reset_index(drop=True)
    axes[1].barh(d2["variable"], d2["importancia"], color=COL_EST, edgecolor="#0f172a", lw=0.5)
    for i, r in d2.iterrows():
        if r["importancia"] > 0:
            axes[1].text(r["importancia"] + 0.01, i, f"{r['importancia']*100:.1f}%", va="center", fontsize=8, fontweight="bold")
    axes[1].set_xlim(0, d2["importancia"].max() * 1.18)
    axes[1].set_title("Importancia Decision Tree — Top 14 Estudiante")
    axes[1].set_xlabel("Importancia relativa (reducción de impureza)")

    fig.tight_layout()
    _save(fig, "fig17_importancia_variables.png")


def generate_all_figures(df_clean, partitions, nmi_matrices, msts, p5, p6) -> list[str]:
    """Genera las 17 figuras 300 DPI en figuras/ y retorna la lista de archivos."""
    _setup_style()
    plot_fig01(df_clean, partitions)
    plot_fig02()
    plot_fig03(nmi_matrices)
    plot_fig04(nmi_matrices, p5["df_doc"])
    plot_fig05(msts)
    plot_fig06(msts)
    plot_fig07(p5["df_doc"])
    plot_fig08(p5["df_est"])
    plot_fig09(p5["j_mst_df"])
    plot_fig10(p5["j_methods"])
    plot_fig11(p5["j_nb_df"])
    plot_fig12(p6["reg_df"])
    plot_fig13(p6["reg_art"])
    plot_fig14(p6["out_df"])
    plot_fig15(p6["cls50_df"])
    plot_fig16(p6["cls50_df"], p6["cls50_art"], p6["cls25_df"], p6["cls25_art"])
    plot_fig17(p6["reg_art"]["imp_doc"], p6["reg_art"]["imp_est"])
    return sorted(p.name for p in FIGURES_DIR.glob("fig*.png"))
