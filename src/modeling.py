"""
Leakage-free ML modeling, 10-Fold Stratified CV, Hold-Out 80:20, GridSearchCV tuning,
4-scenario comparative experiments, and latency profiling (ms).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier, export_text

from src.data_loader import (
    ALL_FEATURES,
    RAW_FEATURES,
    SPECIES_ORDER,
    add_engineered_features,
    deduplicate_dataset,
    load_bezdek_iris,
    load_uci_iris,
)

RANDOM_STATE = 42
ALGO_NAMES = ["KNN", "Decision Tree", "Gaussian NB", "Random Forest"]


def get_label_encoder() -> LabelEncoder:
    """Return a fitted LabelEncoder with 0=Iris-setosa, 1=Iris-versicolor, 2=Iris-virginica."""
    le = LabelEncoder()
    le.fit(SPECIES_ORDER)
    return le


def build_base_estimator(algo_name: str, use_scaler: bool = True) -> Pipeline:
    """Build a leakage-free Pipeline for the requested algorithm."""
    if algo_name == "KNN":
        clf = KNeighborsClassifier(n_neighbors=5)
    elif algo_name == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    elif algo_name == "Gaussian NB":
        clf = GaussianNB()
    elif algo_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Algoritma tidak dikenal: {algo_name}")

    steps = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def _evaluate_pipeline(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    cv: StratifiedKFold,
) -> Dict[str, Any]:
    """Evaluate a pipeline with 10-Fold Stratified CV, Hold-Out 80:20, and ms profiling."""
    scoring = {
        "acc": "accuracy",
        "prec": "precision_macro",
        "rec": "recall_macro",
        "f1": "f1_macro",
        "roc_auc": "roc_auc_ovr",
    }
    X_arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    cv_res = cross_validate(pipe, X_arr, y, cv=cv, scoring=scoring, n_jobs=1)

    # Hold-Out 80:20
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_arr, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_pred_te = pipe.predict(X_te)
    infer_ms = (time.perf_counter() - t1) * 1000.0
    holdout_acc = accuracy_score(y_te, y_pred_te)

    return {
        "CV Accuracy": float(np.mean(cv_res["test_acc"])),
        "CV Std Dev": float(np.std(cv_res["test_acc"])),
        "Hold-Out Acc": float(holdout_acc),
        "Macro Precision": float(np.mean(cv_res["test_prec"])),
        "Macro Recall": float(np.mean(cv_res["test_rec"])),
        "Macro F1-Score": float(np.mean(cv_res["test_f1"])),
        "ROC-AUC (OvR)": float(np.mean(cv_res["test_roc_auc"])),
        "Train Time (ms)": float(train_ms),
        "Inference Time (ms)": float(infer_ms),
    }


def run_scenario_1() -> pd.DataFrame:
    """
    Skenario 1: Perbandingan performa pada:
    (1a) iris.data mentah (150), (1b) bezdekIris.data (150), (1c) bezdekIris.data deduplikasi (149).
    """
    le = get_label_encoder()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    df_uci = load_uci_iris()
    df_bez = load_bezdek_iris()
    df_clean, _ = deduplicate_dataset(df_bez)

    datasets = [
        ("1a. iris.data (150)", df_uci),
        ("1b. bezdekIris.data (150)", df_bez),
        ("1c. bezdekIris Clean (149)", df_clean),
    ]

    rows = []
    for ds_label, df in datasets:
        X = df[RAW_FEATURES]
        y = le.transform(df["species"])
        for algo in ALGO_NAMES:
            pipe = build_base_estimator(algo, use_scaler=True)
            metrics = _evaluate_pipeline(pipe, X, y, cv)
            rows.append({"Skenario": ds_label, "Algoritma": algo, **metrics})

    return pd.DataFrame(rows)


def run_scenario_2(df_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Skenario 2: Dampak Preprocessing pada bezdekIris Clean (149):
    (2a) 4 Fitur Raw, (2b) 4 Fitur + StandardScaler, (2c) 4 Fitur + 3 Rekayasa + StandardScaler.
    """
    le = get_label_encoder()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    df_eng = add_engineered_features(df_clean)
    y = le.transform(df_eng["species"])

    configs = [
        ("2a. 4 Fitur Raw", RAW_FEATURES, False),
        ("2b. 4 Fitur + StandardScaler", RAW_FEATURES, True),
        ("2c. 7 Fitur (Raw+Rekayasa) + StandardScaler", ALL_FEATURES, True),
    ]

    rows = []
    for cfg_label, feat_cols, use_scaler in configs:
        X = df_eng[feat_cols]
        for algo in ALGO_NAMES:
            pipe = build_base_estimator(algo, use_scaler=use_scaler)
            metrics = _evaluate_pipeline(pipe, X, y, cv)
            rows.append({"Konfigurasi": cfg_label, "Algoritma": algo, **metrics})

    return pd.DataFrame(rows)


def run_scenario_3_tuning(
    df_clean: pd.DataFrame, use_engineered: bool = True
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Skenario 3: Hyperparameter Tuning via GridSearchCV (10-Fold Stratified CV).
    Returns (best_models_dict, tuning_summary_df).
    """
    le = get_label_encoder()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    df_work = add_engineered_features(df_clean) if use_engineered else df_clean.copy()
    feat_cols = ALL_FEATURES if use_engineered else RAW_FEATURES
    X = df_work[feat_cols].to_numpy()
    y = le.transform(df_work["species"])

    param_grids = {
        "KNN": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {
                "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan", "minkowski"],
            },
        ),
        "Decision Tree": (
            Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {
                "clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [2, 3, 4, 5, None],
                "clf__min_samples_split": [2, 4, 6],
                "clf__min_samples_leaf": [1, 2, 3],
                "clf__ccp_alpha": [0.0, 0.005, 0.01, 0.02],
            },
        ),
        "Gaussian NB": (
            Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
            {
                "clf__var_smoothing": np.logspace(-9, -2, 8),
            },
        ),
        "Random Forest": (
            Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=RANDOM_STATE))]),
            {
                "clf__n_estimators": [50, 100, 200],
                "clf__max_depth": [3, 4, 5, None],
                "clf__max_features": ["sqrt", "log2", None],
                "clf__criterion": ["gini", "entropy"],
            },
        ),
    }

    best_estimators: Dict[str, Any] = {}
    summary_rows = []

    for algo, (pipe, grid) in param_grids.items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=1)
        gs.fit(X, y)
        best_estimators[algo] = gs.best_estimator_
        clean_params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        summary_rows.append(
            {
                "Algoritma": algo,
                "Best CV Accuracy": float(gs.best_score_),
                "Best Parameters": str(clean_params),
            }
        )

    return best_estimators, pd.DataFrame(summary_rows)


def compute_validation_curves(df_clean: pd.DataFrame, use_engineered: bool = True) -> Dict[str, pd.DataFrame]:
    """Compute validation curve data for key hyperparameters of each algorithm."""
    le = get_label_encoder()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    df_work = add_engineered_features(df_clean) if use_engineered else df_clean.copy()
    feat_cols = ALL_FEATURES if use_engineered else RAW_FEATURES
    X = df_work[feat_cols].to_numpy()
    y = le.transform(df_work["species"])

    curves: Dict[str, pd.DataFrame] = {}

    # KNN: n_neighbors
    knn_rows = []
    for k in [1, 3, 5, 7, 9, 11, 13, 15]:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=k))])
        res = cross_validate(pipe, X, y, cv=cv, scoring="accuracy", return_train_score=True, n_jobs=1)
        knn_rows.append({
            "Param": k,
            "Train Accuracy": float(np.mean(res["train_score"])),
            "CV Accuracy": float(np.mean(res["test_score"])),
        })
    curves["KNN (n_neighbors)"] = pd.DataFrame(knn_rows)

    # Decision Tree: max_depth
    dt_rows = []
    for d in [1, 2, 3, 4, 5, 6]:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE))])
        res = cross_validate(pipe, X, y, cv=cv, scoring="accuracy", return_train_score=True, n_jobs=1)
        dt_rows.append({
            "Param": d,
            "Train Accuracy": float(np.mean(res["train_score"])),
            "CV Accuracy": float(np.mean(res["test_score"])),
        })
    curves["Decision Tree (max_depth)"] = pd.DataFrame(dt_rows)

    # Gaussian NB: var_smoothing
    gnb_rows = []
    for vs in np.logspace(-9, -2, 8):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB(var_smoothing=float(vs)))])
        res = cross_validate(pipe, X, y, cv=cv, scoring="accuracy", return_train_score=True, n_jobs=1)
        gnb_rows.append({
            "Param": f"{vs:.0e}",
            "Train Accuracy": float(np.mean(res["train_score"])),
            "CV Accuracy": float(np.mean(res["test_score"])),
        })
    curves["Gaussian NB (var_smoothing)"] = pd.DataFrame(gnb_rows)

    # Random Forest: n_estimators
    rf_rows = []
    for n_est in [10, 25, 50, 100, 150, 200]:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=n_est, max_depth=4, random_state=RANDOM_STATE))])
        res = cross_validate(pipe, X, y, cv=cv, scoring="accuracy", return_train_score=True, n_jobs=1)
        rf_rows.append({
            "Param": n_est,
            "Train Accuracy": float(np.mean(res["train_score"])),
            "CV Accuracy": float(np.mean(res["test_score"])),
        })
    curves["Random Forest (n_estimators)"] = pd.DataFrame(rf_rows)

    return curves


def run_scenario_4_evaluation(
    df_clean: pd.DataFrame,
    best_estimators: Dict[str, Any],
    use_engineered: bool = True,
) -> Dict[str, Any]:
    """
    Skenario 4: Complete evaluation of tuned models:
    - Leaderboard metrics (10-Fold CV + Hold-Out 80:20 + ms profiling)
    - Out-of-fold 3x3 Confusion Matrices
    - Multi-Class ROC-AUC (OvR) curves
    """
    le = get_label_encoder()
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    df_work = add_engineered_features(df_clean) if use_engineered else df_clean.copy()
    feat_cols = ALL_FEATURES if use_engineered else RAW_FEATURES
    X = df_work[feat_cols].to_numpy()
    y = le.transform(df_work["species"])
    y_bin = label_binarize(y, classes=[0, 1, 2])

    leaderboard_rows = []
    conf_matrices: Dict[str, np.ndarray] = {}
    roc_data: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, float]]] = {}

    for algo, pipe in best_estimators.items():
        metrics = _evaluate_pipeline(pipe, X, y, cv)
        leaderboard_rows.append({"Algoritma": algo, **metrics})

        y_oof_pred = cross_val_predict(pipe, X, y, cv=cv, n_jobs=1)
        y_oof_prob = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)

        conf_matrices[algo] = confusion_matrix(y, y_oof_pred, labels=[0, 1, 2])

        class_rocs = {}
        for cls_idx in range(3):
            fpr, tpr, _ = roc_curve(y_bin[:, cls_idx], y_oof_prob[:, cls_idx])
            roc_auc = auc(fpr, tpr)
            class_rocs[cls_idx] = (fpr, tpr, float(roc_auc))
        roc_data[algo] = class_rocs

    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(
        by=["CV Accuracy", "ROC-AUC (OvR)"], ascending=False
    ).reset_index(drop=True)

    return {
        "leaderboard": leaderboard_df,
        "confusion_matrices": conf_matrices,
        "roc_data": roc_data,
    }


def get_decision_tree_rules(dt_pipeline: Pipeline, feature_names: List[str]) -> str:
    """Extract human-readable IF-THEN taxonomic rules from the fitted Decision Tree."""
    dt_model = dt_pipeline.named_steps["clf"]
    return export_text(dt_model, feature_names=feature_names, decimals=3)


def fit_production_bundle(df_clean: pd.DataFrame, best_estimators: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fit all 4 tuned models on the full 149-sample deduplicated dataset
    for both 7-feature (raw + engineered) and 4-feature (raw) live prediction.
    """
    le = get_label_encoder()
    df_eng = add_engineered_features(df_clean)
    X_all = df_eng[ALL_FEATURES]
    X_raw = df_eng[RAW_FEATURES]
    y = le.transform(df_eng["species"])

    fitted_all = {}
    fitted_raw = {}
    for algo, pipe in best_estimators.items():
        from sklearn.base import clone
        m_all = clone(pipe)
        m_all.fit(X_all, y)
        fitted_all[algo] = m_all

        m_raw = clone(pipe)
        m_raw.fit(X_raw, y)
        fitted_raw[algo] = m_raw

    return {
        "models_all": fitted_all,
        "models_raw": fitted_raw,
        "label_encoder": le,
        "all_features": ALL_FEATURES,
        "raw_features": RAW_FEATURES,
        "species_order": SPECIES_ORDER,
    }
