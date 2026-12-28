"""Fase 6: Validación mediante Machine Learning (Decision Tree Regressor y MLPRegressor)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from config import FIGURES_DIR, OUTPUTS_DIR, RANDOM_STATE, TARGET_COL, TEST_SIZE, VARIABLE_DICT


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula R2, RMSE y MAE."""
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
    }


def train_and_evaluate(
    df_clean: pd.DataFrame,
    selected_vars: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Entrena Decision Tree y MLP con variables seleccionadas (y compara vs todas las 62)."""
    all_vars = list(VARIABLE_DICT.keys())
    y = df_clean[TARGET_COL].values

    # División 80/20 estratificada por cuartiles de gasto_pc para representatividad
    strata = pd.qcut(y, q=4, labels=False)
    idx_train, idx_test = train_test_split(
        np.arange(len(df_clean)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=strata,
    )

    results = []
    artifacts = {}

    for subset_name, cols in [
        (f"Seleccionadas ({len(selected_vars)} vars)", selected_vars),
        (f"Completas ({len(all_vars)} vars)", all_vars),
    ]:
        X_train = df_clean.iloc[idx_train][cols].values
        X_test = df_clean.iloc[idx_test][cols].values
        y_train = y[idx_train]
        y_test = y[idx_test]

        # 1. Decision Tree Regressor (ajuste de max_depth mediante CV en entrenamiento)
        dt_grid = GridSearchCV(
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            param_grid={"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [5, 10, 15]},
            cv=5,
            scoring="r2",
            n_jobs=-1,
        )
        dt_grid.fit(X_train, y_train)
        dt_best = dt_grid.best_estimator_
        y_pred_dt = dt_best.predict(X_test)
        m_dt = _eval_metrics(y_test, y_pred_dt)
        results.append({
            "Conjunto": subset_name,
            "Modelo": "Decision Tree Regressor",
            "Hiperparametros": f"max_depth={dt_best.max_depth}, min_leaf={dt_best.min_samples_leaf}",
            **m_dt,
        })

        # 2. Artificial Neural Network (MLPRegressor con StandardScaler)
        mlp_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1.0,
                max_iter=1500,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=RANDOM_STATE,
            )),
        ])
        mlp_pipe.fit(X_train, y_train)
        y_pred_mlp = mlp_pipe.predict(X_test)
        m_mlp = _eval_metrics(y_test, y_pred_mlp)
        results.append({
            "Conjunto": subset_name,
            "Modelo": "MLPRegressor (ANN)",
            "Hiperparametros": "capas=(64,32), relu, alpha=1.0",
            **m_mlp,
        })

        if subset_name.startswith("Seleccionadas"):
            artifacts["y_test"] = y_test
            artifacts["y_pred_dt"] = y_pred_dt
            artifacts["y_pred_mlp"] = y_pred_mlp
            artifacts["dt_importances"] = pd.DataFrame({
                "variable": cols,
                "importancia": dt_best.feature_importances_,
            }).sort_values("importancia", ascending=False)
            artifacts["n_train"] = len(idx_train)
            artifacts["n_test"] = len(idx_test)

    results_df = pd.DataFrame(results)
    return results_df, artifacts


def plot_ml_results(results_df: pd.DataFrame, artifacts: dict) -> None:
    """Genera gráfico 300 DPI de valores reales vs predichos e importancia de características."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    y_test = artifacts["y_test"]
    y_dt = artifacts["y_pred_dt"]
    y_mlp = artifacts["y_pred_mlp"]
    imp_df = artifacts["dt_importances"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    lim_max = float(max(y_test.max(), y_dt.max(), y_mlp.max())) * 1.05

    # Panel A: Decision Tree
    r2_dt = results_df.iloc[0]["R2"]
    rmse_dt = results_df.iloc[0]["RMSE"]
    axes[0].scatter(y_test, y_dt, alpha=0.65, color="#2b8cbe", edgecolor="#111111", linewidth=0.4, s=36)
    axes[0].plot([0, lim_max], [0, lim_max], "r--", lw=1.5, label="Identidad (y = x)")
    axes[0].set_title(f"Decision Tree (14 vars)\n$R^2={r2_dt:.4f}$, RMSE=S/ {rmse_dt:.1f}", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Gasto per cápita real (S/)", fontsize=9.5)
    axes[0].set_ylabel("Gasto per cápita predicho (S/)", fontsize=9.5)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel B: MLPRegressor
    r2_mlp = results_df.iloc[1]["R2"]
    rmse_mlp = results_df.iloc[1]["RMSE"]
    axes[1].scatter(y_test, y_mlp, alpha=0.65, color="#e6550d", edgecolor="#111111", linewidth=0.4, s=36)
    axes[1].plot([0, lim_max], [0, lim_max], "r--", lw=1.5, label="Identidad (y = x)")
    axes[1].set_title(f"MLPRegressor ANN (14 vars)\n$R^2={r2_mlp:.4f}$, RMSE=S/ {rmse_mlp:.1f}", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Gasto per cápita real (S/)", fontsize=9.5)
    axes[1].set_ylabel("Gasto per cápita predicho (S/)", fontsize=9.5)
    axes[1].legend(loc="upper left", fontsize=8.5)

    # Panel C: Importancia de características (Decision Tree)
    sns.barplot(data=imp_df, y="variable", x="importancia", color="#2ca02c",
                edgecolor="#111111", linewidth=0.4, ax=axes[2])
    axes[2].set_title("Importancia de Variables\n(Decision Tree Regressor)", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Importancia relativa (reducción de impureza)", fontsize=9.5)
    axes[2].set_ylabel("Variable seleccionada", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_ml_evaluacion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_phase6(df_clean: pd.DataFrame, selected_vars: list[str]) -> tuple[pd.DataFrame, dict]:
    """Ejecuta la Fase 6 y guarda métricas y gráficos de evaluación ML."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df, artifacts = train_and_evaluate(df_clean, selected_vars)
    results_df.to_csv(OUTPUTS_DIR / "resultados_ml.csv", index=False)
    artifacts["dt_importances"].to_csv(OUTPUTS_DIR / "importancia_dt.csv", index=False)
    plot_ml_results(results_df, artifacts)
    return results_df, artifacts
