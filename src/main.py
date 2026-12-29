"""Script principal reproducible: ejecuta Fases 1 a 6 y genera los 17 gráficos a 300 DPI."""

import json
from config import OUTPUTS_DIR
from phase1_data import run_phase1
from phase2_nmi import run_phase2
from phase3_4_mst import run_phase3_4
from phase5_sensitivity import run_phase5
from phase6_ml import run_phase6


def main() -> None:
    print("=== FASE 1: Preparación y Partición de Datos ===")
    df_clean, partitions, stats1 = run_phase1()
    print(f"Hogares Puno: {stats1['n_total_puno']} | Variables predictoras: {stats1['n_features']}")

    print("\n=== FASE 2: Información Mutua Normalizada (IMN) ===")
    nmi_matrices = run_phase2(partitions)
    print("Matrices IMN calculadas para:", list(nmi_matrices.keys()))

    print("\n=== FASES 3 y 4: Grafo Ponderado y MST (Kruskal) ===")
    _, msts, mst_summary = run_phase3_4(nmi_matrices)
    for row in mst_summary:
        print(row)

    print("\n=== FASE 5: Selección Dual (Docente + Estudiante) e Índice de Jaccard ===")
    p5 = run_phase5(nmi_matrices, msts, n_select=14)
    print("Top 14 Docente:", p5["vars_doc"])
    print("Top 14 Estudiante:", p5["vars_est"])
    print("Jaccard métodos:", p5["j_methods"])

    print("\n=== FASE 6: Validación ML (Regresión, Outliers y Clasificación B2C/W2C) ===")
    p6 = run_phase6(df_clean, p5["vars_doc"], p5["vars_est"], p5["j_methods"])
    print("\n-- Regresión --")
    print(p6["reg_df"].to_string(index=False))
    print("\n-- Clasificación B2C vs W2C --")
    print(p6["cls50_df"].to_string(index=False))

    print("\n=== GENERACIÓN DE GRÁFICOS (300 DPI en figuras/final/) ===")
    # El módulo de figuras lee los CSV producidos por las seis fases.
    from figuras_final import draw
    draw()
    figs = [f"final/fig{i:02}.png" for i in range(1, 18)]
    print(f"{len(figs)} figuras generadas:", figs)

    resumen = {
        "fase1": stats1,
        "fase3_4_mst": mst_summary,
        "fase5_docente_14": p5["vars_doc"],
        "fase5_estudiante_14": p5["vars_est"],
        "fase5_jaccard_metodos": p5["j_methods"],
        "fase5_jaccard_mst": p5["j_mst_df"].to_dict(),
        "fase6_consenso_info": p6["consenso_info"],
        "fase6_regresion": p6["reg_df"].to_dict(orient="records"),
        "fase6_outliers": p6["out_df"].to_dict(orient="records"),
        "fase6_clasificacion_50": p6["cls50_df"].to_dict(orient="records"),
        "fase6_clasificacion_25": p6["cls25_df"].to_dict(orient="records"),
        "n_train": p6["reg_art"]["n_train"],
        "n_test": p6["reg_art"]["n_test"],
        "figuras_generadas": figs,
    }
    with open(OUTPUTS_DIR / "resumen_resultados.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nPipeline completado exitosamente. Resultados en outputs/ y figuras/.")


if __name__ == "__main__":
    main()
