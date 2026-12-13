# Breast Cancer Diagnosis App (Streamlit)

## Isi folder

```
app.py                     <- aplikasi Streamlit
selector.py                <- class CorrelationSelector (wajib ada, dipakai model)
requirements.txt
.streamlit/config.toml     <- tema pink
breast-cancer.csv          <- salin dari Kaggle
breast_cancer_model.pkl    <- hasil notebook (bagian 6)
model_results.pkl          <- hasil sel tambahan di notebook (lihat di bawah)
```

## 1. Tambahkan sel ini di notebook (setelah sel `joblib.dump(artifact, ...)`)

```python
# Simpan hasil evaluasi semua model untuk halaman "Model" di Streamlit
roc_data, cm_data = {}, {}
for name, m in models.items():
    p = m.predict_proba(X_test_sel)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    roc_data[name] = {'fpr': fpr.round(4).tolist(), 'tpr': tpr.round(4).tolist(),
                      'auc': float(roc_auc_score(y_test, p))}
    cm_data[name] = confusion_matrix(y_test, m.predict(X_test_sel)).tolist()

cm_tuned = confusion_matrix(y_test, (test_proba >= best_threshold).astype(int)).tolist()

results = {
    'best_name': best_name,
    'cv_mean': cv_mean,
    'cv_std': cv_std,
    'test_metrics': evaluation_df,
    'threshold_df': threshold_df,
    'roc': roc_data,
    'confusion': cm_data,
    'confusion_tuned': cm_tuned,
    'threshold_curve': {'thresholds': np.round(thresholds, 2).tolist(),
                        'f2': [float(v) for v in f2]},
}
joblib.dump(results, 'model_results.pkl')
print('Hasil evaluasi disimpan ke model_results.pkl')
```

Lalu unduh `breast_cancer_model.pkl`, `model_results.pkl`, dan `selector.py`
dari folder Output Kaggle (`/kaggle/working`).

## 2. Samakan versi scikit-learn

Di Kaggle jalankan `import sklearn; print(sklearn.__version__)`, lalu ubah baris
`scikit-learn` di `requirements.txt` menjadi versi itu, misalnya `scikit-learn==1.2.2`.
Model .pkl harus dibuka dengan versi scikit-learn yang sama.

## 3. Jalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Untuk online: unggah folder ini ke GitHub, lalu deploy di https://share.streamlit.io
(pilih `app.py` sebagai main file).
