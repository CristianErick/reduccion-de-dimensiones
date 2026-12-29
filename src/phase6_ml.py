"""Fase 6: Validación ML rigurosa — Regresión (cruda y log), sensibilidad a outliers y Clasificación B2C/W2C y B4C/W4C."""

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    median_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

from config import OUTPUTS_DIR, RANDOM_STATE, TARGET_COL, TEST_SIZE, VARIABLE_DICT


def _eval_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula R2, RMSE, MAE, MdAE y exactitud por tolerancia ±30% y ±50%."""
    rel_err = np.abs(y_true - y_pred) / np.maximum(y_true, 1e-9)
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "MdAE": round(float(median_absolute_error(y_true, y_pred)), 2),
        "Tol30_pct": round(float(100.0 * np.mean(rel_err <= 0.30)), 2),
        "Tol50_pct": round(float(100.0 * np.mean(rel_err <= 0.50)), 2),
    }


def _eval_cls(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Calcula Accuracy (%), Precision, Recall, F1, ROC-AUC y matriz de confusión."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Accuracy_pct": round(float(100.0 * accuracy_score(y_true, y_pred)), 2),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def build_feature_sets(vars_doc: list[str], vars_est: list[str], j_methods: dict) -> tuple[list[tuple[str, list[str]]], dict]:
    """Construye los conjuntos de variables válidos a evaluar (incluye Consenso solo si >= 3 vars)."""
    all_vars = list(VARIABLE_DICT.keys())
    inter = j_methods["interseccion"]
    union = j_methods["union"]

    sets = [
        (f"Completas ({len(all_vars)} vars)", all_vars),
        (f"Docente ({len(vars_doc)} vars)", vars_doc),
        (f"Estudiante ({len(vars_est)} vars)", vars_est),
    ]
    consenso_info = {"evaluado": len(inter) >= 3, "n": len(inter), "variables": inter}
    if len(inter) >= 3:
        sets.append((f"Consenso ({len(inter)} vars)", inter))
    sets.append((f"Unión ({len(union)} vars)", union))
    return sets, consenso_info


def _fit_reg_pair(X_train: np.ndarray, y_train: np.ndarray):
    """Ajusta DecisionTreeRegressor y MLPRegressor con GridSearchCV de 5 pliegues."""
    dt_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        param_grid={"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [5, 10, 15, 20]},
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    dt_grid.fit(X_train, y_train)

    mlp_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            activation="relu",
            solver="adam",
            max_iter=1500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=RANDOM_STATE,
        )),
    ])
    mlp_grid = GridSearchCV(
        mlp_pipe,
        param_grid={
            "mlp__hidden_layer_sizes": [(32, 16), (64, 32)],
            "mlp__alpha": [0.1, 1.0, 5.0],
            "mlp__learning_rate_init": [0.001, 0.005],
        },
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp_grid.fit(X_train, y_train)

    return dt_grid.best_estimator_, mlp_grid.best_estimator_, mlp_grid.best_params_


def _fit_cls_pair(X_train: np.ndarray, y_train: np.ndarray):
    """Ajusta DecisionTreeClassifier y MLPClassifier con GridSearchCV de 5 pliegues."""
    dt_grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid={"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [5, 10, 15, 20]},
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    dt_grid.fit(X_train, y_train)

    mlp_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            activation="relu",
            solver="adam",
            max_iter=1500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=RANDOM_STATE,
        )),
    ])
    mlp_grid = GridSearchCV(
        mlp_pipe,
        param_grid={
            "mlp__hidden_layer_sizes": [(32, 16), (64, 32)],
            "mlp__alpha": [0.1, 1.0, 5.0],
            "mlp__learning_rate_init": [0.001, 0.005],
        },
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp_grid.fit(X_train, y_train)

    return dt_grid.best_estimator_, mlp_grid.best_estimator_, mlp_grid.best_params_


def run_regression_validation(
    df_clean: pd.DataFrame,
    feature_sets: list[tuple[str, list[str]]],
    vars_doc: list[str],
    vars_est: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Ejecuta validación de regresión en escala cruda y logarítmica, más sensibilidad a outliers."""
    y = df_clean[TARGET_COL].values
    y_log = np.log(y)
    strata = pd.qcut(y, q=4, labels=False)

    idx_train, idx_test = train_test_split(
        np.arange(len(df_clean)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=strata,
    )
    y_train, y_test = y[idx_train], y[idx_test]
    y_log_train, y_log_test = y_log[idx_train], y_log[idx_test]

    reg_rows = []
    outlier_rows = []
    pred_store = {}
    imp_doc_df = None
    imp_est_df = None

    for set_name, cols in feature_sets:
        X_train = df_clean.iloc[idx_train][cols].values
        X_test = df_clean.iloc[idx_test][cols].values

        # 1. Escala cruda
        dt_raw, mlp_raw, mlp_raw_params = _fit_reg_pair(X_train, y_train)
        pred_dt_raw = dt_raw.predict(X_test)
        pred_mlp_raw = mlp_raw.predict(X_test)

        # 2. Escala logarítmica estándar
        dt_log, mlp_log, mlp_log_params = _fit_reg_pair(X_train, y_log_train)
        pred_dt_log = dt_log.predict(X_test)
        pred_mlp_log = mlp_log.predict(X_test)
        pred_dt_exp = np.exp(pred_dt_log)
        pred_mlp_exp = np.exp(pred_mlp_log)

        m_dt_raw = _eval_reg(y_test, pred_dt_raw)
        m_mlp_raw = _eval_reg(y_test, pred_mlp_raw)
        m_dt_exp = _eval_reg(y_test, pred_dt_exp)
        m_mlp_exp = _eval_reg(y_test, pred_mlp_exp)

        r2_dt_log = round(float(r2_score(y_log_test, pred_dt_log)), 4)
        r2_mlp_log = round(float(r2_score(y_log_test, pred_mlp_log)), 4)

        reg_rows.append({
            "Conjunto": set_name,
            "Modelo": "Decision Tree Regressor",
            "Hiperparametros_crudo": f"depth={dt_raw.max_depth}, leaf={dt_raw.min_samples_leaf}",
            "R2_crudo": m_dt_raw["R2"],
            "RMSE_crudo": m_dt_raw["RMSE"],
            "MAE_crudo": m_dt_raw["MAE"],
            "MdAE_crudo": m_dt_raw["MdAE"],
            "Tol30_crudo": m_dt_raw["Tol30_pct"],
            "Tol50_crudo": m_dt_raw["Tol50_pct"],
            "R2_log": r2_dt_log,
            "RMSE_log_exp": m_dt_exp["RMSE"],
            "MAE_log_exp": m_dt_exp["MAE"],
            "MdAE_log_exp": m_dt_exp["MdAE"],
            "Tol30_log_exp": m_dt_exp["Tol30_pct"],
            "Tol50_log_exp": m_dt_exp["Tol50_pct"],
        })
        reg_rows.append({
            "Conjunto": set_name,
            "Modelo": "MLPRegressor (ANN)",
            "Hiperparametros_crudo": (
                f"capas={mlp_raw_params['mlp__hidden_layer_sizes']}, "
                f"alpha={mlp_raw_params['mlp__alpha']}, lr={mlp_raw_params['mlp__learning_rate_init']}"
            ),
            "R2_crudo": m_mlp_raw["R2"],
            "RMSE_crudo": m_mlp_raw["RMSE"],
            "MAE_crudo": m_mlp_raw["MAE"],
            "MdAE_crudo": m_mlp_raw["MdAE"],
            "Tol30_crudo": m_mlp_raw["Tol30_pct"],
            "Tol50_crudo": m_mlp_raw["Tol50_pct"],
            "R2_log": r2_mlp_log,
            "RMSE_log_exp": m_mlp_exp["RMSE"],
            "MAE_log_exp": m_mlp_exp["MAE"],
            "MdAE_log_exp": m_mlp_exp["MdAE"],
            "Tol30_log_exp": m_mlp_exp["Tol30_pct"],
            "Tol50_log_exp": m_mlp_exp["Tol50_pct"],
        })

        pred_store[set_name] = {
            "dt_raw": pred_dt_raw,
            "mlp_raw": pred_mlp_raw,
            "dt_log": pred_dt_log,
            "mlp_log": pred_mlp_log,
            "dt_exp": pred_dt_exp,
            "mlp_exp": pred_mlp_exp,
        }

        if set_name.startswith("Docente"):
            imp_doc_df = pd.DataFrame({
                "variable": cols,
                "bloque": [VARIABLE_DICT[c][0] for c in cols],
                "importancia": dt_raw.feature_importances_,
            }).sort_values("importancia", ascending=False).reset_index(drop=True)

        if set_name.startswith("Estudiante"):
            imp_est_df = pd.DataFrame({
                "variable": cols,
                "bloque": [VARIABLE_DICT[c][0] for c in cols],
                "importancia": dt_raw.feature_importances_,
            }).sort_values("importancia", ascending=False).reset_index(drop=True)

        # Análisis de sensibilidad frente a outliers en test (0%, 0.5%/máximo, 1%, 2%, 5%)
        order_desc = np.argsort(-y_test)
        cuts = [
            ("0% (Todos)", 0),
            ("0.4% (Sin máx. S/ 6,766)", 1),
            ("1% extremo", max(1, int(round(0.01 * len(y_test))))),
            ("2% extremo", max(2, int(round(0.02 * len(y_test))))),
            ("5% extremo", max(5, int(round(0.05 * len(y_test))))),
        ]
        for cut_lbl, k_drop in cuts:
            keep_idx = order_desc[k_drop:]
            yt_sub = y_test[keep_idx]
            for mname, ypred in [("Decision Tree", pred_dt_raw), ("MLPRegressor", pred_mlp_raw)]:
                yp_sub = ypred[keep_idx]
                ev = _eval_reg(yt_sub, yp_sub)
                outlier_rows.append({
                    "Conjunto": set_name,
                    "Modelo": mname,
                    "Escenario_outliers": cut_lbl,
                    "n_excluidos": k_drop,
                    "n_eval": len(yt_sub),
                    "R2": ev["R2"],
                    "RMSE": ev["RMSE"],
                    "MAE": ev["MAE"],
                    "MdAE": ev["MdAE"],
                })

    artifacts = {
        "n_train": len(idx_train),
        "n_test": len(idx_test),
        "y_test": y_test,
        "y_log_test": y_log_test,
        "pred_store": pred_store,
        "imp_doc": imp_doc_df,
        "imp_est": imp_est_df,
    }
    return pd.DataFrame(reg_rows), pd.DataFrame(outlier_rows), artifacts


def run_classification_task(
    df_sub: pd.DataFrame,
    y_cls: np.ndarray,
    feature_sets: list[tuple[str, list[str]]],
    task_label: str,
) -> tuple[pd.DataFrame, dict]:
    """Ejecuta clasificación binaria estratificada 80/20 para DT y MLP."""
    idx_train, idx_test = train_test_split(
        np.arange(len(df_sub)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )
    y_train, y_test = y_cls[idx_train], y_cls[idx_test]

    rows = []
    roc_data = {}
    cm_store = {}

    for set_name, cols in feature_sets:
        X_train = df_sub.iloc[idx_train][cols].values
        X_test = df_sub.iloc[idx_test][cols].values

        dt_clf, mlp_clf, mlp_params = _fit_cls_pair(X_train, y_train)

        for mname, model, hparam in [
            ("Decision Tree Classifier", dt_clf, f"depth={dt_clf.max_depth}, leaf={dt_clf.min_samples_leaf}"),
            ("MLPClassifier (ANN)", mlp_clf, f"capas={mlp_params['mlp__hidden_layer_sizes']}, alpha={mlp_params['mlp__alpha']}"),
        ]:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            ev = _eval_cls(y_test, y_pred, y_prob)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            rows.append({
                "Tarea": task_label,
                "Conjunto": set_name,
                "Modelo": mname,
                "Hiperparametros": hparam,
                "n_train": len(idx_train),
                "n_test": len(idx_test),
                **ev,
            })
            roc_data[(set_name, mname)] = (fpr, tpr, ev["ROC_AUC"])
            cm_store[(set_name, mname)] = np.array([[ev["TN"], ev["FP"]], [ev["FN"], ev["TP"]]])

    return pd.DataFrame(rows), {"roc": roc_data, "cm": cm_store, "n_train": len(idx_train), "n_test": len(idx_test)}


def run_phase6(
    df_clean: pd.DataFrame,
    vars_doc: list[str],
    vars_est: list[str],
    j_methods: dict,
) -> dict:
    """Ejecuta validación completa: Regresión (cruda + log + outliers) y Clasificación (B2C/W2C + B4C/W4C)."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_sets, consenso_info = build_feature_sets(vars_doc, vars_est, j_methods)
    reg_df, out_df, reg_art = run_regression_validation(df_clean, feature_sets, vars_doc, vars_est)

    # Clasificación binaria B2C (1) vs W2C (0), n = 1,122 (excluye hogar mediano exacto en índice 561)
    n50 = len(df_clean) // 2
    df_50 = pd.concat([df_clean.iloc[:n50], df_clean.iloc[len(df_clean) - n50:]], ignore_index=True)
    y_50 = np.array([1] * n50 + [0] * n50)
    cls50_df, cls50_art = run_classification_task(df_50, y_50, feature_sets, "B2C vs W2C (50%)")

    # Clasificación auxiliar B4C (1) vs W4C (0), n = 560
    n25 = len(df_clean) // 4
    df_25 = pd.concat([df_clean.iloc[:n25], df_clean.iloc[len(df_clean) - n25:]], ignore_index=True)
    y_25 = np.array([1] * n25 + [0] * n25)
    cls25_df, cls25_art = run_classification_task(df_25, y_25, feature_sets, "B4C vs W4C (25%)")

    predictions = {"real": reg_art["y_test"]}
    for name, values in reg_art["pred_store"].items():
        predictions[name] = values["mlp_raw"]
    pd.DataFrame(predictions).to_csv(OUTPUTS_DIR / "predicciones_mlp.csv", index=False)
    reg_df.to_csv(OUTPUTS_DIR / "resultados_ml_regresion.csv", index=False)
    out_df.to_csv(OUTPUTS_DIR / "resultados_ml_sensibilidad_outliers.csv", index=False)
    cls50_df.to_csv(OUTPUTS_DIR / "resultados_ml_clasificacion_b2c_w2c.csv", index=False)
    cls25_df.to_csv(OUTPUTS_DIR / "resultados_ml_clasificacion_b4c_w4c.csv", index=False)
    if reg_art["imp_doc"] is not None:
        reg_art["imp_doc"].to_csv(OUTPUTS_DIR / "importancia_dt_docente.csv", index=False)
    if reg_art["imp_est"] is not None:
        reg_art["imp_est"].to_csv(OUTPUTS_DIR / "importancia_dt_estudiante.csv", index=False)

    return {
        "feature_sets": feature_sets,
        "consenso_info": consenso_info,
        "reg_df": reg_df,
        "out_df": out_df,
        "reg_art": reg_art,
        "cls50_df": cls50_df,
        "cls50_art": cls50_art,
        "cls25_df": cls25_df,
        "cls25_art": cls25_art,
    }
