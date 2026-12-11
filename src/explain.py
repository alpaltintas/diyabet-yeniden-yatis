"""Açıklanabilirlik: SHAP özet grafiği ve Permutation Importance."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from . import config
from .evaluate import save_fig, save_table

# SHAP kütüphanesinin sonuçları etkilemeyen bilgilendirme uyarıları.
warnings.filterwarnings("ignore", module="shap")
warnings.filterwarnings("ignore", message=".*LightGBM binary classifier.*")
warnings.filterwarnings("ignore", message=".*NumPy global RNG.*")


def shap_summary(pipeline, X_train, X_test, n_samples=3000):
    """SHAP değerlerini ön işlenmiş öznitelikler üzerinde hesaplar."""
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    names = prep.get_feature_names_out()
    sample = X_test.sample(min(n_samples, len(X_test)), random_state=config.SEED)
    Z = pd.DataFrame(prep.transform(sample), columns=names)

    if hasattr(model, "booster_"):          # LightGBM
        values = shap.TreeExplainer(model).shap_values(Z)
    elif hasattr(model, "coef_"):           # Lojistik Regresyon
        background = pd.DataFrame(prep.transform(
            X_train.sample(100, random_state=config.SEED)), columns=names)
        values = shap.LinearExplainer(model, background).shap_values(Z)
    else:                                   # MLP: model bağımsız, daha yavaş
        background = shap.kmeans(prep.transform(
            X_train.sample(500, random_state=config.SEED)), 20)
        Z = Z.iloc[:300]
        explainer = shap.KernelExplainer(lambda a: model.predict_proba(a)[:, 1], background)
        values = explainer.shap_values(Z.values, nsamples=500)
    if isinstance(values, list):
        values = values[-1]

    shap.summary_plot(values, Z, max_display=15, show=False)
    save_fig("shap_summary")
    plt.show()

    table = pd.DataFrame({"Öznitelik": names, "Ortalama |SHAP|": np.abs(values).mean(axis=0)})
    table = table.sort_values("Ortalama |SHAP|", ascending=False).reset_index(drop=True)
    save_table(table, "shap_onem")
    return table


def permutation_table(pipeline, X_test, y_test, n_repeats=5):
    """Ham sütunlar karıştırıldığında test PR-AUC'sinin ne kadar düştüğü."""
    result = permutation_importance(pipeline, X_test, y_test, scoring="average_precision",
                                    n_repeats=n_repeats, random_state=config.SEED)
    table = pd.DataFrame({"Öznitelik": X_test.columns,
                          "PR-AUC düşüşü": result.importances_mean,
                          "Std": result.importances_std})
    table = table.sort_values("PR-AUC düşüşü", ascending=False).reset_index(drop=True)
    save_table(table, "permutation_onem")

    top = table.head(15).iloc[::-1]
    plt.figure(figsize=(7, 4.8))
    plt.barh(top["Öznitelik"], top["PR-AUC düşüşü"], xerr=top["Std"], color="#4f81bd")
    plt.xlabel("PR-AUC düşüşü")
    plt.title("Permutation Importance (test seti)")
    save_fig("permutation_importance")
    plt.show()
    return table
