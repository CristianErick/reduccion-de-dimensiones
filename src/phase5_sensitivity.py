"""Fase 5: Selección estructural dual (Método Docente y Método Estudiante), Índice de Jaccard y Anexo S(v)."""

import json
import numpy as np
import pandas as pd
import networkx as nx

from config import OUTPUTS_DIR, TARGET_COL, VARIABLE_DICT


def compute_teacher_method(
    nmi_matrices: dict[str, pd.DataFrame],
    msts: dict[str, nx.Graph],
    n_select: int = 14,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Método 1 (Docente / Pizarra): Diferencia absoluta de sumas IMN por variable.
    Ordena por Delta_25 = |Sum_B4C - Sum_W4C|, desempate por Delta_prom y orden alfabético.
    """
    vars62 = list(VARIABLE_DICT.keys())
    parts = ["B2C", "W2C", "B4C", "W4C"]

    # Preparar matrices con diagonal = 0.0
    zero_mats = {}
    for p in parts:
        mat = nmi_matrices[p].copy()
        arr = mat.to_numpy(copy=True)
        np.fill_diagonal(arr, 0.0)
        zero_mats[p] = pd.DataFrame(arr, index=mat.index, columns=mat.columns)

    records = []
    for v in vars62:
        s_b2c = float(zero_mats["B2C"].loc[v].sum())
        s_w2c = float(zero_mats["W2C"].loc[v].sum())
        s_b4c = float(zero_mats["B4C"].loc[v].sum())
        s_w4c = float(zero_mats["W4C"].loc[v].sum())

        # Verificación numérica de equivalencia en distancia d = 1 - IMN (62 pares por fila)
        d_b4c = float((1.0 - zero_mats["B4C"].loc[v].drop(v)).sum())
        d_w4c = float((1.0 - zero_mats["W4C"].loc[v].drop(v)).sum())

        delta_50 = abs(s_b2c - s_w2c)
        delta_25 = abs(s_b4c - s_w4c)
        delta_dist_25 = abs(d_b4c - d_w4c)
        delta_prom = 0.5 * (delta_50 + delta_25)

        k_b4c = int(msts["B4C"].degree(v))
        k_w4c = int(msts["W4C"].degree(v))

        records.append({
            "variable": v,
            "bloque": VARIABLE_DICT[v][0],
            "descripcion": VARIABLE_DICT[v][1],
            "Sum_B2C": round(s_b2c, 4),
            "Sum_W2C": round(s_w2c, 4),
            "Delta_50": round(delta_50, 4),
            "Sum_B4C": round(s_b4c, 4),
            "Sum_W4C": round(s_w4c, 4),
            "Delta_25": round(delta_25, 4),
            "Delta_dist_25": round(delta_dist_25, 4),
            "Delta_prom": round(delta_prom, 4),
            "k_B4C": k_b4c,
            "k_W4C": k_w4c,
            "dk_25": abs(k_b4c - k_w4c),
        })

    df = (
        pd.DataFrame(records)
        .sort_values(
            by=["Delta_25", "Delta_prom", "variable"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    df.insert(0, "rank_docente", np.arange(1, len(df) + 1))
    selected = df.head(n_select)["variable"].tolist()
    return df, selected


def compute_student_method(
    msts: dict[str, nx.Graph],
    n_select: int = 14,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Método 2 (Estudiante / Fácil): Grado acumulado K_total en los 4 MST.
    Desempate determinista: (K_total, N_no_hoja, IMN_vecinos, orden alfabético inverso).
    """
    vars62 = list(VARIABLE_DICT.keys())
    parts = ["B2C", "W2C", "B4C", "W4C"]

    records = []
    for v in vars62:
        degs = [int(msts[p].degree(v)) for p in parts]
        k_total = sum(degs)
        k_prom = k_total / 4.0
        n_no_hoja = sum(1 for k in degs if k >= 2)
        imn_vecinos = float(
            np.mean([sum(msts[p][v][nb]["imn"] for nb in msts[p].neighbors(v)) for p in parts])
        )

        records.append({
            "variable": v,
            "bloque": VARIABLE_DICT[v][0],
            "descripcion": VARIABLE_DICT[v][1],
            "k_B2C": degs[0],
            "k_W2C": degs[1],
            "k_B4C": degs[2],
            "k_W4C": degs[3],
            "K_total": k_total,
            "k_prom": round(k_prom, 2),
            "N_no_hoja": n_no_hoja,
            "IMN_vecinos": round(imn_vecinos, 4),
        })

    df = (
        pd.DataFrame(records)
        .sort_values(
            by=["K_total", "N_no_hoja", "IMN_vecinos", "variable"],
            ascending=[False, False, False, True],
        )
        .reset_index(drop=True)
    )
    df.insert(0, "rank_estudiante", np.arange(1, len(df) + 1))
    selected = df.head(n_select)["variable"].tolist()
    return df, selected


def compute_jaccard_analyses(
    msts: dict[str, nx.Graph],
    vars_doc: list[str],
    vars_est: list[str],
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Calcula el Índice de Jaccard en 3 niveles: aristas MST 4x4, métodos 14 vs 14, y vecindario B4C vs W4C."""
    parts = ["B2C", "W2C", "B4C", "W4C"]

    # Nivel 1: Matriz 4x4 de aristas de los MST
    edge_sets = {p: {tuple(sorted((u, v))) for u, v in msts[p].edges()} for p in parts}
    j_mat = pd.DataFrame(index=parts, columns=parts, dtype=float)
    for p1 in parts:
        for p2 in parts:
            e1, e2 = edge_sets[p1], edge_sets[p2]
            j_mat.loc[p1, p2] = round(len(e1 & e2) / len(e1 | e2), 4)

    # Nivel 2: Concordancia entre Método Docente (A) y Método Estudiante (B)
    set_a = set(vars_doc)
    set_b = set(vars_est)
    inter = [v for v in vars_est if v in set_a]
    solo_a = [v for v in vars_doc if v not in set_b]
    solo_b = [v for v in vars_est if v not in set_a]
    union = vars_doc + [v for v in vars_est if v not in set_a]
    j_methods = {
        "n_docente": len(set_a),
        "n_estudiante": len(set_b),
        "n_interseccion": len(inter),
        "n_union": len(union),
        "jaccard": round(len(inter) / len(union), 4),
        "interseccion": inter,
        "solo_docente": solo_a,
        "solo_estudiante": solo_b,
        "union": union,
    }

    # Nivel 3: Estabilidad de vecindario por variable entre B4C y W4C
    nb_rows = []
    for v in VARIABLE_DICT:
        nb_b4c = set(msts["B4C"].neighbors(v))
        nb_w4c = set(msts["W4C"].neighbors(v))
        u_nb = nb_b4c | nb_w4c
        i_nb = nb_b4c & nb_w4c
        j_v = len(i_nb) / len(u_nb) if u_nb else 0.0
        nb_rows.append({
            "variable": v,
            "bloque": VARIABLE_DICT[v][0],
            "descripcion": VARIABLE_DICT[v][1],
            "deg_B4C": len(nb_b4c),
            "deg_W4C": len(nb_w4c),
            "vecinos_comunes": len(i_nb),
            "vecinos_union": len(u_nb),
            "jaccard_vecindario": round(j_v, 4),
            "vecinos_B4C": ", ".join(sorted(nb_b4c)),
            "vecinos_W4C": ", ".join(sorted(nb_w4c)),
            "en_docente_14": v in set_a,
            "en_estudiante_14": v in set_b,
        })

    nb_df = (
        pd.DataFrame(nb_rows)
        .sort_values(by=["jaccard_vecindario", "vecinos_union", "variable"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    return j_mat, j_methods, nb_df


def compute_legacy_sv_metrics(msts: dict[str, nx.Graph]) -> pd.DataFrame:
    """Calcula el índice compuesto histórico S(v) únicamente para referencia en el Anexo técnico."""
    order = ["B2C", "W2C", "B4C", "W4C"]
    all_nodes = [n for n in msts["B2C"].nodes() if n != TARGET_COL]
    betw_maps = {k: nx.betweenness_centrality(msts[k], weight="weight", normalized=True) for k in order}
    close_maps = {k: nx.closeness_centrality(msts[k], distance="weight") for k in order}

    records = []
    for node in all_nodes:
        degs = [msts[k].degree(node) for k in order]
        betws = [betw_maps[k][node] for k in order]
        closes = [close_maps[k][node] for k in order]
        n_active = sum(1 for d in degs if d >= 2)
        records.append({
            "variable": node,
            "bloque": VARIABLE_DICT[node][0],
            "deg_mean": round(float(np.mean(degs)), 4),
            "betw_mean": round(float(np.mean(betws)), 4),
            "close_mean": round(float(np.mean(closes)), 4),
            "estabilidad_puente": round(n_active / 4.0, 2),
        })

    df = pd.DataFrame(records)
    for col in ["deg_mean", "betw_mean", "close_mean"]:
        cmin, cmax = df[col].min(), df[col].max()
        df[f"{col}_norm"] = (df[col] - cmin) / (cmax - cmin + 1e-12)
    df["score_estructural"] = (
        0.35 * df["deg_mean_norm"]
        + 0.35 * df["betw_mean_norm"]
        + 0.15 * df["close_mean_norm"]
        + 0.15 * df["estabilidad_puente"]
    ).round(4)
    return df.sort_values("score_estructural", ascending=False).reset_index(drop=True)


def run_phase5(
    nmi_matrices: dict[str, pd.DataFrame],
    msts: dict[str, nx.Graph],
    n_select: int = 14,
) -> dict:
    """Ejecuta Fase 5A (Docente), Fase 5B (Estudiante), Fase 5C (Jaccard) y exporta resultados."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df_doc, vars_doc = compute_teacher_method(nmi_matrices, msts, n_select=n_select)
    df_est, vars_est = compute_student_method(msts, n_select=n_select)
    j_mst_df, j_methods, j_nb_df = compute_jaccard_analyses(msts, vars_doc, vars_est)
    df_legacy = compute_legacy_sv_metrics(msts)

    df_doc.to_csv(OUTPUTS_DIR / "ranking_docente_62.csv", index=False)
    df_doc.head(n_select).to_csv(OUTPUTS_DIR / "seleccion_docente_14.csv", index=False)
    df_est.to_csv(OUTPUTS_DIR / "ranking_estudiante_62.csv", index=False)
    df_est.head(n_select).to_csv(OUTPUTS_DIR / "seleccion_estudiante_14.csv", index=False)
    j_mst_df.to_csv(OUTPUTS_DIR / "jaccard_mst_4x4.csv")
    j_nb_df.to_csv(OUTPUTS_DIR / "jaccard_vecindario_nodos.csv", index=False)
    df_legacy.to_csv(OUTPUTS_DIR / "anexo_sv_legacy.csv", index=False)

    with open(OUTPUTS_DIR / "jaccard_metodos.json", "w", encoding="utf-8") as f:
        json.dump(j_methods, f, indent=2, ensure_ascii=False)

    return {
        "df_doc": df_doc,
        "vars_doc": vars_doc,
        "df_est": df_est,
        "vars_est": vars_est,
        "j_mst_df": j_mst_df,
        "j_methods": j_methods,
        "j_nb_df": j_nb_df,
        "df_legacy": df_legacy,
    }
