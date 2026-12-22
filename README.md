# Klasifikasi Aktivitas Fisik Lansia Menggunakan XGBoost dan LightGBM Berdasarkan Ekstraksi Fitur CNN dan Statistik

Repositori ini berisi kode dan hasil eksperimen skripsi:

**Deananda Viany Manalu** (2026). *Klasifikasi Aktivitas Fisik Lansia Menggunakan XGBoost dan LightGBM Berdasarkan Ekstraksi Fitur CNN dan Statistik*. Skripsi, Program Studi S-1 Sistem Informasi, Fakultas Sains dan Teknologi, Universitas Airlangga.

Pembimbing: Dr. Indah Werdiningsih, S.Si., M.Kom. dan Dr. Ir. Dyah Herawatie, M.Si.

## Ringkasan

Penelitian ini membandingkan 13 skema klasifikasi tiga aktivitas lansia (*walking*, *shuffling*, *standing*) pada dataset HAR70+:

| Skema | Pendekatan | Ekstraksi fitur | Classifier |
|---|---|---|---|
| 1–6 | CNN-based | Fitur GAP ResNet18 / Xception / ResNet50 (citra *scalogram* CWT) | XGBoost, LightGBM |
| 7–9 | CNN (baseline) | – | ResNet18, Xception, ResNet50 |
| 10–11 | Non-CNN | 190 fitur statistik domain waktu | XGBoost, LightGBM |
| 12–13 | Boosting (baseline) | Sinyal hasil *resampling* (208 sampel × 6 sumbu) | XGBoost, LightGBM |

Hasil terbaik (rata-rata 10 model per *fold* pada data *testing*): **fitur statistik + XGBoost**, *accuracy* 91,00 ± 0,54%, *precision* 87,91 ± 0,84%, *recall* 87,04 ± 0,96%, F1-*score* 87,47 ± 0,87%.

## Dataset

HAR70+ dari UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/780/har70

Dataset **tidak disertakan** di repositori ini. Unduh dari tautan di atas, lalu letakkan ke-18 file CSV (501.csv–518.csv) di folder `har70plus/` pada folder utama.

## Urutan kode

| No | File | Dijalankan di | Isi | Subbab skripsi |
|---|---|---|---|---|
| 1 | `notebook/01_data_segmentasi_split.ipynb` | Lokal | Pemuatan data, segmentasi, pembagian data 70:15:15 | 4.1.1–4.1.3 |
| 2 | `notebook/02_cwt_scalogram.ipynb` | Lokal | Transformasi CWT menjadi citra *scalogram* | 4.1.4 |
| 3 | `notebook/03_1_cnn_tuning_solver_lr_kaggle.py` | Kaggle (GPU) | *Fine-tuning* CNN tahap 1: *optimizer* dan *learning rate* | 4.1.5 |
| 4 | `notebook/03_2_gabung_tuning_solver_lr.ipynb` | Lokal | Penggabungan hasil tahap 1 | 4.1.5 |
| 5 | `notebook/03_3_cnn_tuning_lanjutan_kaggle.py` | Kaggle (GPU) | *Fine-tuning* CNN tahap 2, model akhir, ekstraksi fitur GAP | 4.1.5–4.1.6 |
| 6 | `notebook/03_4_gabung_cnn_final.ipynb` | Lokal | Penggabungan hasil tahap 2 | 4.1.5–4.1.6 |
| 7 | `notebook/04_fitur_statistik.ipynb` | Lokal | Ekstraksi 190 fitur statistik domain waktu | 4.1.7 |
| 8 | `notebook/05_klasifikasi_boosting.ipynb` | Lokal | Grid search + 10-fold CV, model akhir skema 1–6 dan 10–11 | 4.1.9 |
| 9 | `notebook/06_klasifikasi_boosting_baseline.ipynb` | Lokal | *Resampling* dan klasifikasi baseline skema 12–13 | 4.1.8–4.1.9 |
| 10 | `notebook/03_5_cnn_10fold_kaggle.py` | Kaggle (GPU) | Pelatihan ulang CNN per *fold* (skema 7–9) | 4.1.10 |
| 11 | `notebook/07_evaluasi_per_fold.ipynb` | Lokal | Evaluasi 10 model per *fold* pada data *testing* | 4.1.10 |

## Struktur folder

```
├── notebook/            kode (urutan di atas)
├── log/                 catatan keluaran setiap kode
├── segmen_har70.csv     daftar 2.402 segmen hasil segmentasi
├── split_har70.csv      pembagian training / validation / testing
├── scalogram_index.csv  indeks citra scalogram
├── cnn_putaran1/        hasil tahap 1 fine-tuning CNN
├── cnn_final/           hasil tahap 2 dan indeks fitur GAP
├── hasil_fold_cnn/      hasil CNN per fold
├── fitur_statistik/     daftar dan sumber 190 fitur statistik
├── boosting/            hasil skema 1–6 dan 10–11
├── boosting_baseline/   hasil skema 12–13 dan tabel 13 skema
├── evaluasi_fold/       hasil evaluasi 10 model per fold
└── gambar/              contoh sinyal dan scalogram (Gambar 4.1–4.2)
```

File berukuran besar tidak disertakan: dataset HAR70+, 2.402 citra scalogram (dibuat oleh kode 02), file model CNN dan file fitur GAP (dibuat oleh kode 03_1 dan 03_3), serta file input baseline (dibuat oleh kode 06). Seluruh file tersebut dapat dibuat ulang dengan menjalankan kode sesuai urutan.

## Lingkungan

- Lokal: Python 3.12.1 (VS Code, Jupyter Notebook). Pustaka pada `requirements.txt`.
- Kaggle (GPU): PyTorch 2.11.0 dan timm 1.0.30 untuk kode `03_1`, `03_3`, dan `03_5`.

Pemasangan pustaka lokal:

```
pip install -r requirements.txt
```

Seluruh proses acak menggunakan *random seed* 42 (CNN: 42, 43, 44) agar hasil dapat diulang.
