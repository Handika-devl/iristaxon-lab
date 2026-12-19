# 🪻 IrisTaxon Lab — Dashboard Riset Komparatif Taksonomi Iris

Aplikasi web interaktif berbasis **Python Streamlit** untuk analisis komparatif algoritma **K-Nearest Neighbors (KNN)**, **Decision Tree (CART)**, **Gaussian Naïve Bayes (GNB)**, dan **Random Forest** pada klasifikasi taksonomi spesies tanaman *Iris*.

## Identitas Penelitian
- **Judul:** Analisis Komparatif Algoritma K-Nearest Neighbors (KNN), Decision Tree, dan Gaussian Naïve Bayes pada Klasifikasi Taksonomi Spesies Tanaman Iris: Evaluasi Dampak Diskrepansi Data, Standarisasi Fitur, dan Interpretabilitas Model
- **Penulis:** Handika (`A11.2024.15755`)
- **Institusi:** Program Studi Sarjana Teknik Informatika, Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro (UDINUS) Semarang (2026)
- **Mata Kuliah & Dosen:** Penambang Data — Junta Zeniarja, M.Kom

## Struktur Proyek
```text
├── .streamlit/config.toml   # Tema gelap Botanical-Tech
├── assets/style.css         # Custom CSS (Glassmorphism, Pill Tabs, Typography)
├── src/
│   ├── data_loader.py       # Load iris.data vs bezdekIris.data, audit, deduplikasi, feature engineering
│   ├── modeling.py          # Pipeline bebas leakage, 10-Fold Stratified CV, GridSearchCV, 4 skenario
│   ├── visualizations.py    # Plotly dark charts, Matplotlib dark #0F172A, & Dynamic Iris SVG
│   └── ui_components.py     # Hero Banner, Glassmorphism KPI Cards, Badges, & Callouts
├── app.py                   # Entry point & 6 halaman utama
└── requirements.txt         # Dependensi untuk Streamlit Community Cloud
```

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
