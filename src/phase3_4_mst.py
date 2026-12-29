"""Fases 3 y 4: Transformación a grafo ponderado y extracción del MST (algoritmo de Kruskal)."""

import numpy as np
import pandas as pd
import networkx as nx

from config import OUTPUTS_DIR, TARGET_COL, VARIABLE_DICT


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
    return graphs, msts, summary


if __name__ == "__main__":
    from phase1_data import run_phase1
    from phase2_nmi import run_phase2
    _, parts, _ = run_phase1()
    mats = run_phase2(parts)
    _, _, summ = run_phase3_4(mats)
    for row in summ:
        print(row)
