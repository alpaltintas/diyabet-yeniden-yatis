"""Modeller, hiperparametre araması ve eşik (threshold) seçimi."""
import time
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, cross_val_predict,
                                     cross_validate)
from sklearn.preprocessing import FunctionTransformer
from sklearn.neural_network import MLPClassifier

from . import config
from .preprocessing import build_preprocessor

# MLP'de epoch sayısı (max_iter) bilerek sınırlı ve bir hiperparametre olarak seçiliyor.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
# Eğitimde hiç görülmeyen nadir kategoriler "seyrek" grubuna atanıyor (beklenen davranış).
warnings.filterwarnings("ignore", message="Found unknown categories")


def model_zoo():
    """Her model için (tahminci, küçük hiperparametre ızgarası)."""
    return {
        "Lojistik Regresyon": (
            LogisticRegression(max_iter=3000),
            {"model__C": [0.01, 0.1, 1.0]},
        ),
        "LightGBM": (
            LGBMClassifier(learning_rate=0.02, min_child_samples=100, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           random_state=config.SEED, deterministic=True,
                           force_row_wise=True, verbose=-1),
            {"model__num_leaves": [15, 31], "model__n_estimators": [200, 400]},
        ),
        "MLP": (
            MLPClassifier(batch_size=512, alpha=1e-2, random_state=config.SEED),
            {"model__hidden_layer_sizes": [(32,), (64, 32)], "model__max_iter": [10, 25]},
        ),
    }


def build_pipeline(estimator, columns, use_smote=True) -> Pipeline:
    # imblearn Pipeline, SMOTE'u yalnızca fit sırasında uygular; doğrulama/test
    # verisine sentetik örnek asla karışmaz.
    sampler = SMOTE(random_state=config.SEED) if use_smote else "passthrough"
    return Pipeline([
        ("prep", build_preprocessor(columns)),
        ("smote", sampler),
        ("model", clone(estimator)),
    ])


def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def train_all(X_train, y_train, groups_train, n_jobs=1, verbose=True):
    """3 model x (SMOTE'lu, SMOTE'suz) deneylerini çalıştırır.

    Hiperparametreler SMOTE'lu hatta, 3 katlı hasta bazlı çapraz doğrulama ile
    PR-AUC'ye göre seçilir. SMOTE'suz deneyde aynı hiperparametreler kullanılır;
    böylece iki sonuç arasındaki tek fark SMOTE olur.
    """
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=config.SEED)
    folds = list(cv.split(X_train, y_train, groups_train))
    results, search_rows = {}, []

    for name, (estimator, grid) in model_zoo().items():
        start = time.time()
        search = GridSearchCV(build_pipeline(estimator, X_train.columns), grid,
                              scoring="average_precision", cv=folds, n_jobs=n_jobs,
                              refit=False)
        search.fit(X_train, y_train)
        best = search.best_params_
        for params, mean, std in zip(search.cv_results_["params"],
                                     search.cv_results_["mean_test_score"],
                                     search.cv_results_["std_test_score"]):
            search_rows.append({"model": name, "params": str(params),
                                "cv_pr_auc": mean, "std": std})

        for use_smote in (True, False):
            label = f"{name} ({'SMOTE' if use_smote else 'SMOTE yok'})"
            pipe = build_pipeline(estimator, X_train.columns, use_smote).set_params(**best)
            # Eşik, test setine bakmadan, eğitim içi (out-of-fold) tahminlerden seçilir.
            oof = cross_val_predict(pipe, X_train, y_train, cv=folds,
                                    method="predict_proba", n_jobs=n_jobs)[:, 1]
            pipe.fit(X_train, y_train)
            results[label] = {
                "pipeline": pipe,
                "params": best,
                "threshold": best_f1_threshold(y_train, oof),
                "cv_pr_auc": average_precision_score(y_train, oof),
            }
            if verbose:
                print(f"{label:35s} CV PR-AUC={results[label]['cv_pr_auc']:.4f}")
        if verbose:
            print(f"  -> {name}: {time.time() - start:.0f} sn, en iyi: {best}")

    return results, pd.DataFrame(search_rows)


def smote_diagnostic(X_train, y_train, groups_train, params):
    """SMOTE LightGBM'i neden kötüleştiriyor?

    Hipotez: SMOTE, One-Hot sütunlarında 0 ile 1 arasında kesirli değerler üretiyor
    ve ağaçlar gerçek hayatta olmayan bu değerleri öğreniyor. Test etmek için
    SMOTE sonrası bu sütunları yuvarlayan üçüncü bir deney yapıyoruz.
    Yalnızca eğitim verisi (çapraz doğrulama) kullanılır.
    """
    prep = build_preprocessor(X_train.columns)
    Z = prep.fit_transform(X_train, y_train)
    start = sum(len(cols) for _, _, cols in prep.transformers_[:2])  # One-Hot bloğunun başı
    Z_res, _ = SMOTE(random_state=config.SEED).fit_resample(Z, y_train)
    synthetic = Z_res[len(Z):, start:]
    fractional = float(((synthetic > 1e-9) & (synthetic < 1 - 1e-9)).any(axis=1).mean())

    def round_onehot(A):
        A = A.copy()
        A[:, start:] = np.round(A[:, start:])
        return A

    estimator = model_zoo()["LightGBM"][0]
    plain = build_pipeline(estimator, X_train.columns, use_smote=False)
    smote = build_pipeline(estimator, X_train.columns, use_smote=True)
    rounded = Pipeline([("prep", build_preprocessor(X_train.columns)),
                        ("smote", SMOTE(random_state=config.SEED)),
                        ("round", FunctionTransformer(round_onehot)),
                        ("model", clone(estimator))])
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=config.SEED)
    folds = list(cv.split(X_train, y_train, groups_train))
    rows = []
    for name, pipe in [("SMOTE yok", plain), ("SMOTE", smote), ("SMOTE + yuvarlama", rounded)]:
        pipe.set_params(**params)
        scores = cross_validate(pipe, X_train, y_train, cv=folds,
                                scoring=["average_precision", "roc_auc"])
        rows.append({"Deney": name,
                     "CV PR-AUC": scores["test_average_precision"].mean(),
                     "CV ROC-AUC": scores["test_roc_auc"].mean()})
    return pd.DataFrame(rows), fractional
