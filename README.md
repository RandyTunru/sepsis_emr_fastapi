# Studi Kasus AI Engineer — README

## Deskripsi singkat

Proyek ini menyediakan API prediksi berbasis ensemble model untuk tugas klasifikasi (mis. deteksi kelas A vs B). Pendekatan utama:

- Preprocessing terstandardisasi (scaling, imputasi, encoding).
- Ensemble model menggunakan kombinasi model berbasis pohon (XGBoost) dan ANN dengan teknik soft-voting (bobot 50/50 antara kedua model)
- API ringan untuk inferensi real-time dibangun dengan FastAPI dan dikemas dalam Docker container.

## Ringkasan performa ensemble

Untuk menguji performa model dilakukan menggunakan K-Fold cross-validation (k=5).  
Metrik yang dilaporkan adalah rata-rata antar fold.

- Hasil (rata-rata):  

  - Precision: 1.00  
  - Recall: 1.00  
  - F1-score: 1.00  
  - AUC: 1.00

## Cara membangun image Docker dan menjalankan container (langkah-demi-langkah)

1. Pastikan Docker terinstal dan berjalan di mesin Anda.
2. Struktur proyek:
     - app/
         - main.py (FastAPI app)
         - __init__.py
         - schemas/
         - services/
         - utils/
     - artifacts/
     - train.ipynb
     - Dockerfile
     - environement.yml
     - sepsis_emr_data.csv
     - requirements.txt
     - body.json
     - README.md
3. Bangun image Docker:
     - Buka terminal di root proyek lalu jalankan:

         ```bash
         docker build -t sepsis_app .
         ```

4. Jalankan container secara lokal:
     - Jalankan container dan map port (mis. layanan berjalan di port 8000 di container):

         ```bash
         docker run --name sepsis_app -p 8000:8000 sepsis_app
         ```

     - Akses dokumentasi API di: `http://127.0.0.1:8000/docs`

## Contoh permintaan ke API

endpoint prediksi adalah POST /predict dan menerima payload berupa JSON, untuk mengubah nilai dari fitur yang ingin dikirim kan silahkan membuka `body.json` dan mengubah nilai dari tiap fitur

Contoh dengan curl:

```bash
 curl.exe -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" --data-binary "@body.json"
```

## Pilihan desain dan asumsi

- Arsitektur & Framework
  - API dibangun menggunakan FastAPI untuk endpoint inferensi yang ringan dan dokumentasi otomatis (/docs).
  - Aplikasi dikemas dalam Docker agar mudah dijalankan konsisten di berbagai lingkungan.
- Model & Ensemble
  - Model akhir adalah soft-voting ensemble yang menggabungkan:
    - XGBoost (model berbasis pohon) — disimpan sebagai xgb_model.json atau via joblib.
    - Neural Network (PyTorch) — disimpan sebagai nn_state.pth (state_dict) beserta metadata arsitektur.
  - Default kombinasi probabilitas menggunakan bobot setara 0.5 / 0.5. Bobot ini dapat dikonfigurasi lewat ensemble_meta.json jika ingin memberi prioritas salah satu model berdasarkan metrik validasi.
- Preprocessing & Konsistensi
  - Semua transformasi (imputasi median, scaling) dikemas dalam ColumnTransformer dan disimpan (preprocessor.joblib) sehingga preprocessing pada inference identik dengan saat training.
  - Asumsi input: fitur numerik sesuai daftar fitur terdefinisi; kolom wajib ada dan bertipe numerik. Missing pada fitur numerik ditangani dengan strategi median imputation.
- Evaluasi & Validasi
  - Validasi model dilakukan dengan KFold
  - Metrik utama: ROC AUC, F1, Precision, Recall.
  