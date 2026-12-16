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

## Terjemahan otomatis ke bahasa Inggris

Pilih **English** pada pemilih bahasa di sidebar. Teks antarmuka diterjemahkan melalui DeepL API Free dan hasilnya di-cache selama 24 jam. Nilai fitur yang dimasukkan pengguna dan hasil prediksinya tidak dikirim ke DeepL.

Atur API key secara lokal di `.streamlit/secrets.toml`:

```toml
DEEPL_AUTH_KEY = "your-deepl-api-key"
```

Jangan commit file secrets. Untuk deployment Streamlit, tambahkan `DEEPL_AUTH_KEY` melalui pengaturan Secrets aplikasi.

