"""Script principal: ejecuta las Fases 1 a 6 del proyecto ENAHO-Puno 2024."""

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

    print("\n=== FASE 5: Análisis de Sensibilidad y Selección ===")
    metrics_df, selected_vars = run_phase5(msts, n_select=14)
    print(f"Variables seleccionadas ({len(selected_vars)}):", selected_vars)

    print("\n=== FASE 6: Validación con Machine Learning ===")
    ml_df, ml_artifacts = run_phase6(df_clean, selected_vars)
    print(ml_df.to_string(index=False))

    resumen = {
        "fase1": stats1,
        "fase3_4_mst": mst_summary,
        "fase5_seleccionadas": selected_vars,
        "fase6_ml": ml_df.to_dict(orient="records"),
        "n_train": ml_artifacts["n_train"],
        "n_test": ml_artifacts["n_test"],
    }
    with open(OUTPUTS_DIR / "resumen_resultados.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nPipeline completado exitosamente. Resultados en outputs/ y figures/.")


if __name__ == "__main__":
    main()
