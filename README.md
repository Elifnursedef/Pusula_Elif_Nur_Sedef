# Pusula Data Science Case — EDA & Preprocessing

**Name:** Elif Nur Sedef  
**Email:** elifnurselvi@gmail.com

## Amaç
Keşifsel Veri Analizi (EDA) + Veri Ön İşleme → modellemeye hazır (temiz, tutarlı, analiz edilebilir) veri oluşturmak.

## Veri
- Kaynak: `data/raw/Talent_Academy_Case_DT_2025.xlsx`
- Gözlem/Sütun: ~2235 × 13
- Hedef değişken: `TedaviSuresi` (seans sayısı)

## Proje Yapısı

Pusula_Elif_Nur_Sedef/
├─ src/
│ ├─ init.py
│ ├─ preprocess.py                          # CLI: python -m src.preprocess ...
│ ├─ utils.py                               # okuma/yazma + add_duplicate_diagnostics
│ └─ features.py                            # OHE + multi-label + ops. rare-cap + winsorization
├─ notebooks/
│ └─ 01_eda.ipynb                           # Keşifsel veri analizi
├─ data/
│ ├─ raw/
│ │ └─ Talent_Academy_Case_DT_2025.xlsx
│ └─ processed/                             # İşlem sonrası çıktılar
├─ requirements.txt
└─ README.md

--How to Run

1) Python 3.13  
2) Kurulum:
   ```bash
   py -3 -m pip install -r requirements.txt
3) notebooks/01_eda.ipynb dosyasını açın.

İlk hücrede proje kökünü ve veriyi otomatik bulan Setup bloğu vardır; hücreleri sırayla çalıştırın.

Çıktılar ve görseller notebook içinde üretilecektir.


--Data & Outputs

Girdi: data/raw/Talent_Academy_Case_DT_2025.xlsx

Çıktılar

