"""Fases 3 y 4: Transformación a grafo ponderado y extracción del MST (algoritmo de Kruskal)."""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import FIGURES_DIR, OUTPUTS_DIR, RANDOM_STATE, TARGET_COL, VARIABLE_DICT


def build_weighted_graph(nmi_mat: pd.DataFrame) -> nx.Graph:
    """Modela la matriz IMN como grafo completo ponderado con distancia d(u, v) = 1 - IMN(u, v)."""
    G = nx.Graph()
    nodes = list(nmi_mat.columns)
    for node in nodes:
        block = "Objetivo" if node == TARGET_COL else VARIABLE_DICT[node][0]
        G.add_node(node, block=block)

    for i in range(len(nodes)):
        u = nodes[i]
        for j in range(i + 1, len(nodes)):
            v = nodes[j]
            imn = float(nmi_mat.iloc[i, j])
            dist = max(0.0, 1.0 - imn)
            G.add_edge(u, v, weight=dist, imn=imn)

    return G


def extract_mst_kruskal(G: nx.Graph) -> nx.Graph:
    """Aplica el algoritmo de Kruskal para extraer el Árbol de Expansión Mínima (MST)."""
    return nx.minimum_spanning_tree(G, weight="weight", algorithm="kruskal")


def _repel_labels(pos: dict, min_dist: float = 0.085, n_iter: int = 80) -> dict:
    """Ajusta posiciones de etiquetas iterativamente para evitar solapamientos."""
    keys = list(pos.keys())
    coords = np.array([pos[k] for k in keys], dtype=float)
    # Normalizar a [-1, 1]
    coords -= coords.mean(axis=0)
    scale = np.abs(coords).max()
    if scale > 0:
        coords /= scale

    label_pos = coords.copy()
    label_pos[:, 1] += 0.032

    for _ in range(n_iter):
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                diff = label_pos[i] - label_pos[j]
                dist = np.linalg.norm(diff)
                if dist < min_dist:
                    if dist < 1e-6:
                        diff = np.array([0.01, 0.01])
                        dist = np.linalg.norm(diff)
                    push = 0.5 * (min_dist - dist) * (diff / dist)
                    label_pos[i] += push
                    label_pos[j] -= push

    return {k: label_pos[idx] for idx, k in enumerate(keys)}, {k: coords[idx] for idx, k in enumerate(keys)}


def _draw_single_mst(ax, mst: nx.Graph, title: str, label_fontsize: float = 6.2) -> None:
    """Dibuja un MST en un eje dado resaltando gasto_pc, grado de nodos y etiquetas limpias."""
    raw_pos = nx.spring_layout(mst, k=0.52, iterations=350, seed=RANDOM_STATE, weight="imn")
    label_pos, node_pos = _repel_labels(raw_pos, min_dist=0.10, n_iter=100)

    degrees = dict(mst.degree())
    block_colors = {
        "Objetivo": "#d62728",
        "Demografía": "#1f77b4",
        "Geografía": "#17becf",
        "Vivienda": "#2ca02c",
        "Servicios": "#ff7f0e",
        "Equipamiento/TIC": "#9467bd",
        "NBI": "#8c564b",
        "Ingresos/Gasto": "#e377c2",
    }

    node_colors = [block_colors.get(mst.nodes[n].get("block", "Otro"), "#7f7f7f") for n in mst.nodes()]
    node_sizes = [
        420 if n == TARGET_COL else 90 + 55 * degrees[n]
        for n in mst.nodes()
    ]

    edge_weights = [mst[u][v]["imn"] for u, v in mst.edges()]
    edge_widths = [0.8 + 4.0 * w for w in edge_weights]

    nx.draw_networkx_edges(mst, node_pos, ax=ax, width=edge_widths, alpha=0.55, edge_color="#555555")
    nx.draw_networkx_nodes(
        mst, node_pos, ax=ax,
        node_color=node_colors, node_size=node_sizes,
        edgecolors="#111111", linewidths=0.7, alpha=0.92,
    )

    # Resaltar gasto_pc con borde dorado
    nx.draw_networkx_nodes(
        mst, node_pos, nodelist=[TARGET_COL], ax=ax,
        node_color="#d62728", node_size=480,
        edgecolors="#ffd700", linewidths=2.2,
    )

    for n in mst.nodes():
        x, y = label_pos[n]
        is_target = (n == TARGET_COL)
        is_hub = degrees[n] >= 4
        ax.text(
            x, y, n,
            fontsize=label_fontsize + (1.3 if is_target else (0.5 if is_hub else 0.0)),
            fontweight="bold" if (is_target or is_hub) else "normal",
            color="#990000" if is_target else "#111111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.axis("off")


def plot_mst_comparison(msts: dict[str, nx.Graph]) -> None:
    """Genera gráfico 300 DPI comparando los 4 MST (B2C, W2C, B4C, W4C) y detalle B4C vs W4C."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    order = ["B2C", "W2C", "B4C", "W4C"]
    titles = {
        "B2C": "MST — B2C (Top 50% Gasto)",
        "W2C": "MST — W2C (Bottom 50% Gasto)",
        "B4C": "MST — B4C (Top 25% Gasto)",
        "W4C": "MST — W4C (Bottom 25% Gasto)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=300)
    for ax, key in zip(axes.ravel(), order):
        _draw_single_mst(ax, msts[key], titles[key], label_fontsize=6.0)

    block_colors = {
        "Objetivo (gasto_pc)": "#d62728",
        "Demografía": "#1f77b4",
        "Geografía": "#17becf",
        "Vivienda": "#2ca02c",
        "Servicios": "#ff7f0e",
        "Equipamiento/TIC": "#9467bd",
        "NBI": "#8c564b",
        "Ingresos/Gasto": "#e377c2",
    }
    patches = [mpatches.Patch(color=c, label=lbl) for lbl, c in block_colors.items()]
    fig.legend(
        handles=patches, loc="lower center", ncol=4, fontsize=9,
        frameon=True, bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Árboles de Expansión Mínima (MST - Kruskal) por Nivel de Presión (Tamaño proporcional al Grado)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.965])
    plt.savefig(FIGURES_DIR / "fig3_mst_comparacion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase3_4(nmi_matrices: dict[str, pd.DataFrame]) -> tuple[dict[str, nx.Graph], dict[str, nx.Graph], list[dict]]:
    """Ejecuta Fases 3 y 4: construye grafos ponderados, extrae MSTs con Kruskal y exporta."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    graphs = {}
    msts = {}
    summary = []

    for key, mat in nmi_matrices.items():
        G = build_weighted_graph(mat)
        mst = extract_mst_kruskal(G)
        graphs[key] = G
        msts[key] = mst

        edges_df = pd.DataFrame([
            {
                "u": u,
                "v": v,
                "distancia": round(d["weight"], 4),
                "imn": round(d["imn"], 4),
            }
            for u, v, d in mst.edges(data=True)
        ]).sort_values("imn", ascending=False)
        edges_df.to_csv(OUTPUTS_DIR / f"mst_edges_{key}.csv", index=False)

        total_weight = sum(d["weight"] for _, _, d in mst.edges(data=True))
        mean_imn = float(np.mean([d["imn"] for _, _, d in mst.edges(data=True)]))
        max_deg = max(dict(mst.degree()).values())
        summary.append({
            "particion": key,
            "n_nodos": mst.number_of_nodes(),
            "n_aristas": mst.number_of_edges(),
            "peso_total_mst": round(total_weight, 4),
            "imn_promedio_mst": round(mean_imn, 4),
            "diametro_saltos": nx.diameter(mst),
            "grado_maximo": max_deg,
        })

    pd.DataFrame(summary).to_csv(OUTPUTS_DIR / "resumen_mst.csv", index=False)
    plot_mst_comparison(msts)
    return graphs, msts, summary


if __name__ == "__main__":
    from phase1_data import run_phase1
    from phase2_nmi import run_phase2
    _, parts, _ = run_phase1()
    mats = run_phase2(parts)
    _, _, summ = run_phase3_4(mats)
    for row in summ:
        print(row)
