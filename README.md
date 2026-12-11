# Diyabet Hastalarında 30 Gün İçinde Yeniden Yatış Tahmini

Yapay Zeka dersi projesi (Modül 3: Tablo verisinde sınıflandırma).

## Veri seti
[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) (UCI).
130 ABD hastanesinden gerçek klinik kayıtlar; sentetik değildir.
Atıf: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). https://doi.org/10.24432/C5230J

## Yöntem
- Hasta bazlı, tabakalı eğitim/test ayrımı (veri sızıntısını önlemek için)
- Eksik veri doldurma, aykırı değer kırpma, One-Hot / Target Encoding, ölçekleme, SMOTE
- Lojistik Regresyon, LightGBM, MLP
- Precision, Recall, F1, ROC-AUC, PR-AUC, Log-Loss
- SHAP ve Permutation Importance

## Sonuçlar (test seti)

| Model | F1 | ROC-AUC | PR-AUC | Log-Loss |
|---|---|---|---|---|
| Lojistik Regresyon (SMOTE) | 0.261 | 0.645 | 0.207 | 0.650 |
| Lojistik Regresyon (SMOTE yok) | 0.276 | 0.662 | 0.217 | 0.337 |
| LightGBM (SMOTE) | 0.219 | 0.578 | 0.167 | 0.566 |
| **LightGBM (SMOTE yok)** | **0.285** | **0.671** | **0.228** | **0.334** |
| MLP (SMOTE) | 0.245 | 0.622 | 0.183 | 0.632 |
| MLP (SMOTE yok) | 0.270 | 0.664 | 0.215 | 0.337 |

Pozitif sınıf oranı (rastgele modelin PR-AUC değeri): 0.114. Ayrıntılar `report/proje_raporu.pdf` içinde.

![SHAP](outputs/figures/shap_summary.png)

## Çalıştırma
Yerelde:
```bash
pip install -r requirements.txt
python main.py
```
Google Colab'da: `notebooks/proje_colab.ipynb` dosyasını açıp hücreleri sırayla çalıştırın.

## Klasör yapısı
```
src/         config, data, preprocessing, models, evaluate, explain
notebooks/   Colab notebook'u
main.py      tüm adımları çalıştırır
outputs/     üretilen grafik ve tablolar
report/      teknik rapor (PDF ve Word)
```

## Tekrarlanabilirlik
Tohum değeri 42'dir. Sonuçlar Python 3.13, scikit-learn 1.9.1, imbalanced-learn 0.14.2,
LightGBM 4.7.0, SHAP 0.54.1 ile üretildi; farklı sürümlerde küçük farklar olabilir.
