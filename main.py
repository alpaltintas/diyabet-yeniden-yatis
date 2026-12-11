"""Tüm projeyi baştan sona çalıştırır:  python main.py"""
import json

import numpy as np

from src import config, data, evaluate, explain, models


def main():
    np.random.seed(config.SEED)

    raw = data.load_raw()
    X, y, groups = data.clean(raw)
    X_train, X_test, y_train, y_test, g_train, g_test = data.split(X, y, groups)

    drop = data.uninformative_columns(X_train)
    evaluate.eda_plots(X_train, y_train, y)
    X_train, X_test = X_train.drop(columns=drop), X_test.drop(columns=drop)

    results, search = models.train_all(X_train, y_train, g_train)
    evaluate.save_table(search, "hiperparametre_arama")

    table = evaluate.test_metrics(results, X_test, y_test, y_train)
    print(table.round(4).to_string(index=False))
    evaluate.curve_plots(results, y_test)
    evaluate.calibration_plot(results, y_test)

    # En iyi model, test setine göre değil çapraz doğrulama PR-AUC'sine göre seçilir.
    best_name = max(results, key=lambda k: results[k]["cv_pr_auc"])
    best = results[best_name]
    print("\nSeçilen model:", best_name)
    print(evaluate.error_analysis(best, X_test, y_test).round(3).to_string(index=False))
    print(explain.shap_summary(best["pipeline"], X_train, X_test).head(15).to_string(index=False))
    print(explain.permutation_table(best["pipeline"], X_test, y_test).head(15).to_string(index=False))

    others = [m for m in results if m.endswith("(SMOTE yok)") and m != best_name]
    print(evaluate.bootstrap_compare(results, y_test, g_test, best_name, others).to_string(index=False))

    lgbm_params = results["LightGBM (SMOTE)"]["params"]
    diag, fractional = models.smote_diagnostic(X_train, y_train, g_train, lgbm_params)
    evaluate.save_table(diag, "smote_inceleme")
    print(diag.to_string(index=False), "\nKesirli sentetik satır oranı:", round(fractional, 3))

    summary = {
        "raw_rows": len(raw), "raw_cols": raw.shape[1], "clean_rows": len(X),
        "patients": int(groups.nunique()), "positive_rate": float(y.mean()),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "shared_patients": len(set(g_train) & set(g_test)),
        "dropped_columns": drop, "n_features": X_train.shape[1],
        "missing_pct": {k: round(float(v) * 100, 2)
                        for k, v in X.isna().mean().items() if v > 0},
        "best_model": best_name,
        "best_params": {k: str(v) for k, v in best["params"].items()},
    }
    (config.TABLE_DIR / "ozet.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
