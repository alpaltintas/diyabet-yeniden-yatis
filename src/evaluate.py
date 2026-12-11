"""Metrikler, karşılaştırma grafikleri ve hata analizi."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config


def save_fig(name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / f"{name}.png", dpi=160, bbox_inches="tight")


def save_table(df, name):
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLE_DIR / f"{name}.csv", index=False)


# ---------------- Keşifsel analiz ----------------
def eda_plots(X_train, y_train, y_all):
    plt.figure(figsize=(4.5, 3.2))
    rates = y_all.value_counts(normalize=True).sort_index() * 100
    plt.bar(["Hayır / >30 gün", "<30 gün"], rates.values, color=["#9bb7d4", "#c0504d"])
    for i, v in enumerate(rates.values):
        plt.text(i, v + 1, f"%{v:.1f}", ha="center")
    plt.ylim(0, 100)
    plt.ylabel("Oran (%)")
    plt.title("Sınıf dağılımı")
    save_fig("sinif_dagilimi")
    plt.show()

    missing = X_train.isna().mean().sort_values(ascending=False)
    missing = missing[missing > 0] * 100
    plt.figure(figsize=(6, 3.2))
    plt.barh(missing.index[::-1], missing.values[::-1], color="#4f81bd")
    plt.xlabel("Eksik değer oranı (%) - eğitim seti")
    save_fig("eksik_degerler")
    plt.show()

    visits = X_train["number_inpatient"].clip(upper=5)
    rate = y_train.groupby(visits).mean() * 100
    plt.figure(figsize=(6, 3.2))
    plt.bar([str(i) if i < 5 else "5+" for i in rate.index], rate.values, color="#4f81bd")
    plt.xlabel("Son 1 yıldaki yatış sayısı")
    plt.ylabel("<30 gün yeniden yatış (%)")
    save_fig("onceki_yatis")
    plt.show()


# ---------------- Test metrikleri ----------------
def test_metrics(results, X_test, y_test, y_train) -> pd.DataFrame:
    rows = []
    for label, res in results.items():
        proba = res["pipeline"].predict_proba(X_test)[:, 1]
        res["proba"] = proba
        pred = (proba >= res["threshold"]).astype(int)
        rows.append({
            "Model": label,
            "Eşik": res["threshold"],
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
            "PR-AUC": average_precision_score(y_test, proba),
            "Log-Loss": log_loss(y_test, proba),
            "F1 (eşik 0.5)": f1_score(y_test, proba >= 0.5),
            "CV PR-AUC": res["cv_pr_auc"],
        })
    # Hiçbir öznitelik kullanmayan taban model: herkese eğitimdeki pozitif oranını ver.
    base = np.full(len(y_test), y_train.mean())
    rows.append({"Model": "Taban (sabit olasılık)", "ROC-AUC": 0.5,
                 "PR-AUC": average_precision_score(y_test, base),
                 "Log-Loss": log_loss(y_test, base)})
    table = pd.DataFrame(rows)
    save_table(table, "test_metrikleri")
    return table


def curve_plots(results, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    colors = {"Lojistik": "#4f81bd", "LightGBM": "#c0504d", "MLP": "#6a9f3a"}
    for label, res in results.items():
        color = colors[label.split()[0]]
        style = "--" if "SMOTE yok" in label else "-"
        fpr, tpr, _ = roc_curve(y_test, res["proba"])
        precision, recall, _ = precision_recall_curve(y_test, res["proba"])
        axes[0].plot(fpr, tpr, color=color, ls=style, label=label)
        axes[1].plot(recall, precision, color=color, ls=style, label=label)
    axes[0].plot([0, 1], [0, 1], color="gray", lw=0.8)
    axes[1].axhline(y_test.mean(), color="gray", lw=0.8)
    axes[0].set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall", ylim=(0, 0.6))
    axes[0].legend(fontsize=7)
    save_fig("roc_pr")
    plt.show()


def calibration_plot(results, y_test):
    plt.figure(figsize=(5.5, 4.3))
    for label, res in results.items():
        if not label.startswith("LightGBM"):
            continue
        true, pred = calibration_curve(y_test, res["proba"], n_bins=10, strategy="quantile")
        plt.plot(pred, true, marker="o", label=label)
    plt.plot([0, 0.8], [0, 0.8], color="gray", lw=0.8, label="Mükemmel kalibrasyon")
    plt.xlabel("Tahmin edilen olasılık")
    plt.ylabel("Gözlenen oran")
    plt.legend(fontsize=8)
    save_fig("kalibrasyon")
    plt.show()


# ---------------- Hata analizi ----------------
def error_analysis(res, X_test, y_test):
    pred = (res["proba"] >= res["threshold"]).astype(int)
    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(4, 3.5))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["Tahmin: Yok", "Tahmin: Var"])
    plt.yticks([0, 1], ["Gerçek: Yok", "Gerçek: Var"])
    plt.title("Karışıklık matrisi")
    save_fig("karisiklik_matrisi")
    plt.show()

    frame = pd.DataFrame({"y": y_test.values, "pred": pred,
                          "inpatient": X_test["number_inpatient"].values,
                          "age": X_test["age"].values})
    frame["Önceki yatış"] = pd.cut(frame["inpatient"], [-1, 0, 1, 2, np.inf],
                                   labels=["0", "1", "2", "3+"])
    frame["Yaş"] = pd.cut(frame["age"], [0, 40, 60, 80, 100],
                          labels=["<40", "40-60", "60-80", "80+"])
    rows = []
    for col in ["Önceki yatış", "Yaş"]:
        for value, part in frame.groupby(col, observed=True):
            rows.append({
                "Grup": col, "Değer": value, "Hasta kaydı": len(part),
                "Gerçek oran": part["y"].mean(),
                "Alarm oranı": part["pred"].mean(),
                "Precision": precision_score(part["y"], part["pred"], zero_division=0),
                "Recall": recall_score(part["y"], part["pred"], zero_division=0),
            })
    table = pd.DataFrame(rows)
    save_table(table, "hata_analizi")
    return table


# ---------------- Modeller arası fark anlamlı mı? ----------------
def bootstrap_compare(results, y_test, groups_test, best_name, others, n_boot=1000):
    """Hasta bazlı eşleştirilmiş bootstrap ile fark için %95 güven aralığı."""
    rng = np.random.default_rng(config.SEED)
    y = y_test.to_numpy()
    patients = list(pd.Series(np.arange(len(y))).groupby(groups_test.to_numpy()).indices.values())
    samples = [np.concatenate([patients[i] for i in rng.integers(0, len(patients), len(patients))])
               for _ in range(n_boot)]
    metrics = {"PR-AUC": average_precision_score, "ROC-AUC": roc_auc_score}
    scores = {(m, name): np.array([f(y[i], results[name]["proba"][i]) for i in samples])
              for m, f in metrics.items() for name in [best_name, *others]}
    rows = []
    for other in others:
        for m, f in metrics.items():
            diff = scores[m, best_name] - scores[m, other]
            low, high = np.percentile(diff, [2.5, 97.5])
            rows.append({"Karşılaştırma": f"{best_name} - {other}", "Metrik": m,
                         "Fark": f(y, results[best_name]["proba"]) - f(y, results[other]["proba"]),
                         "Alt %2.5": low, "Üst %97.5": high})
    table = pd.DataFrame(rows)
    save_table(table, "bootstrap")
    return table
