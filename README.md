# Simulasi Dinamika Akumulasi dan Penyelesaian Pengaduan Masyarakat pada Layanan Publik

Aplikasi web *Dynamic System Modelling* (Streamlit) dengan studi kasus **NYC 311 Service Requests**
(Kaggle: `pablomonleon/311-service-requests-nyc`).

## Struktur
| Berkas | Isi |
|---|---|
| `app.py` | Aplikasi web (6 tab: Data, Struktur Model, Kalibrasi & Validasi, Skenario, Uji Teori, Metodologi) |
| `model.py` | Model stock-flow, integrator Euler & RK4, kalibrasi τ, validasi Barlas, skenario, uji teori |
| `data_utils.py` | Pembacaan CSV 311 per potongan dan agregasi menjadi deret harian |
| `prep_data.py` | Skrip baris perintah untuk membuat `data/harian.csv.gz` |
| `data/` | Tempat file `harian.csv.gz` hasil agregasi |

## Langkah 1 – Siapkan data
1. Unduh dataset dari https://www.kaggle.com/datasets/pablomonleon/311-service-requests-nyc
   (atau di Colab: `!kaggle datasets download -d pablomonleon/311-service-requests-nyc --unzip`).
2. Ringkas data mentah (file asli sangat besar, dibaca per potongan):
   ```bash
   python prep_data.py nama_file_311.csv            # hasil: data/harian.csv.gz
   python prep_data.py nama_file_311.csv --top 12   # jumlah jenis pengaduan teratas
   ```
   Nama kolom (`Created Date`, `Closed Date`, `Complaint Type`, `Borough`) dideteksi otomatis.

## Langkah 2 – Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
Tanpa `data/harian.csv.gz`, file bisa di-upload langsung dari sidebar (CSV mentah atau harian.csv.gz).

## Langkah 3 – Deploy ke Streamlit Community Cloud
1. Buat repositori GitHub, unggah semua berkas **termasuk `data/harian.csv.gz`** (CSV mentah jangan diunggah).
2. Buka https://share.streamlit.io → *Create app* → pilih repositori, branch `main`, file `app.py` → *Deploy*.

## Model
- Stok: Backlog aktif B(t), Pengaduan mangkrak M(t)
- dB/dt = (1−f)·λe − R,  dM/dt = f·λe,  λe = λ + ρB,  R = P(B)·min(B/τ, C)
- Loop: B1 (penyelesaian), R1 (pengaduan berulang), B2 (tekanan kerja)
- Validasi: AME ≤ 5 %, AVE ≤ 30 % (Barlas), MAPE, RMSE, R²; uji kondisi ekstrem; uji konvergensi vs solusi analitik
