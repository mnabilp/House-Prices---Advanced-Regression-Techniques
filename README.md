# House Prices — Advanced Regression Techniques

Sistem prediksi harga jual rumah berdasarkan karakteristik fisik, lokasi, dan kualitas bangunan, menggunakan Random Forest Regressor dengan pipeline preprocessing end-to-end dan evaluasi berbasis RMSLE sesuai standar Kaggle.

> **Catatan:** Project ini merupakan bagian dari Milestone 2 individu pada Hacktiv8 Data Science Bootcamp. Notebook mencakup full pipeline dari EDA, feature engineering, model training & comparison, hyperparameter tuning, hingga inferensi terhadap data baru.

---

## Daftar Isi

- [Latar Belakang](#-latar-belakang)
- [Dataset](#-dataset)
- [Struktur Repository](#-struktur-repository)
- [Alur Project](#-alur-project)
- [Hasil Model](#-hasil-model)
- [Feature Importance](#-feature-importance)
- [Tools & Libraries](#-tools--libraries)
- [Author](#-author)

---

## Latar Belakang

Penetapan harga properti secara akurat merupakan tantangan nyata di industri real estate. Harga rumah dipengaruhi oleh puluhan faktor — mulai dari luas bangunan, kualitas material, lokasi, hingga tahun renovasi — yang membuat penilaian manual menjadi tidak konsisten dan subjektif.

Project ini membangun model machine learning regresi yang mampu memprediksi harga jual rumah (`SalePrice`) secara otomatis berdasarkan 79 fitur deskriptif properti residensial di Ames, Iowa. Prediksi yang dihasilkan dievaluasi menggunakan metrik **RMSLE (Root Mean Squared Logarithmic Error)** sesuai standar kompetisi Kaggle, yang mengukur kesalahan prediksi secara proporsional sehingga adil untuk rumah murah maupun mahal.

---

## Dataset

- **Sumber:** [House Prices — Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- **Total baris (train):** 1.460
- **Total fitur:** 79 fitur + 1 target
- **Target:** `SalePrice` — harga jual rumah dalam USD

**Kondisi dataset:**

- Missing value pada 19 kolom, terbesar pada `PoolQC` (99.5%), `MiscFeature` (96.3%), `Alley` (93.8%), dan `Fence` (80.8%)
- Distribusi target (`SalePrice`) bersifat *right-skewed* (skewness > 1) → dilakukan `log1p` transform saat training
- Tipe data campuran: 35 kolom `int64`, 3 kolom `float64`, 43 kolom `object`

---

## Struktur Repository

```
├── P1M2_house-prices.ipynb     # Notebook utama (EDA → training → inferensi)
├── train.csv                   # Dataset training dari Kaggle
├── sample_submission.csv       # Hasil prediksi pada test.csv (format Kaggle)
├── best_rf_pipe.pkl            # Model Random Forest terbaik (pipeline)
├── transformer.pkl             # Column Transformer (scaler + encoder)
├── list_num_cols_normal.txt    # Daftar kolom numerik distribusi normal
├── list_num_cols_skewed.txt    # Daftar kolom numerik distribusi skewed
├── list_cat_cols.txt           # Daftar kolom kategorik
└── README.md
```

---

## Alur Project

### 1. Exploratory Data Analysis

- Analisis distribusi `SalePrice` → skewness 1.88, right-skewed
- Visualisasi pengaruh `OverallQual` terhadap harga → kualitas 10 rata-rata 8.7× lebih mahal dari kualitas 1
- Analisis per `Neighborhood` → `NoRidge`, `NridgHt`, `StoneBr` tertinggi; `MeadowV`, `IDOTRR`, `BrDale` terendah
- Heatmap korelasi numerik → `OverallQual` (0.79), `GrLivArea` (0.71), `GarageCars` (0.64) paling berkorelasi dengan `SalePrice`

### 2. Feature Engineering

**Handling Missing Values:**

- Kolom kategorik bermakna "tidak punya fitur" (`BsmtQual`, `FireplaceQu`, `GarageType`, dll.) → diisi `'None'`
- `MasVnrArea` → diisi `0`
- `LotFrontage` & `Electrical` → diimputasi via Column Transformer (median/modus dari data latih saja, mencegah data leakage)
- Kolom dengan missing value >80% dihapus: `PoolQC`, `MiscFeature`, `Alley`, `Fence`

**Feature Creation:**

| Fitur Baru   | Formula                                          | Alasan                                       |
| ------------ | ------------------------------------------------ | -------------------------------------------- |
| `house_age`  | `YrSold - YearBuilt`                             | Usia relatif rumah lebih bermakna dari tahun absolut |
| `remod_age`  | `YrSold - YearRemodAdd`                          | Seberapa lama sejak renovasi terakhir         |
| `garage_age` | `YrSold - GarageYrBlt` (0 jika tidak ada garasi) | Usia relatif garasi                           |
| `total_sf`   | `TotalBsmtSF + 1stFlrSF + 2ndFlrSF`             | Total luas bangunan gabungan                  |
| `total_bath` | `FullBath + 0.5×HalfBath + BsmtFullBath + 0.5×BsmtHalfBath` | Total kamar mandi proporsional   |

**Feature Selection:**

Menggunakan uji korelasi non-parametrik (karena banyak kolom berdistribusi skewed):
- Kategorik → **Kendall's Tau** (p-value < 0.05): drop `Street`, `LandContour`, `LotConfig`, `Condition2`
- Numerik → **Spearman** (p-value < 0.05): drop `MSSubClass`, `BsmtFinSF2`, `3SsnPorch`, `YrSold`

**Column Transformer:**

| Tipe Kolom          | Scaler          | Alasan                                  |
| ------------------- | --------------- | --------------------------------------- |
| Numerik (normal)    | `StandardScaler` | Distribusi mendekati normal             |
| Numerik (skewed)    | `RobustScaler`  | Robust terhadap outlier via median & IQR|
| Kategorik           | `OneHotEncoder` | Representasi kategori tanpa asumsi ordinal |

### 3. Model Training & Comparison

5 model dilatih dan dibandingkan menggunakan 3-fold cross-validation:

| Model          | Train R² | Test R² | Train RMSE | Test RMSE |
| -------------- | -------- | ------- | ---------- | --------- |
| KNN            | 0.797    | 0.677   | 0.178      | 0.225     |
| SVR            | 0.793    | 0.735   | 0.174      | 0.202     |
| Decision Tree  | 1.000    | 0.695   | ≈0.000     | 0.218     |
| **Random Forest** | **0.981** | **0.851** | **0.055** | **0.152** |
| XGBoost        | 1.000    | 0.851   | 0.003      | 0.152     |

> Target `SalePrice` di-*log-transform* sebelum training, sehingga RMSE pada tabel di atas setara dengan RMSLE pada skala USD asli.

### 4. Hyperparameter Tuning

Model terpilih **Random Forest** — dipilih karena R² test tertinggi dengan gap overfitting paling terkendali dibandingkan model lain.

Tuning menggunakan `GridSearchCV` (3-fold CV, scoring `r2`):

```python
param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [None, 15],
    'classifier__min_samples_split': [2, 5],
    'classifier__max_features': ['sqrt', 1.0]
}
```

**Best parameters:** `max_depth=15`, `max_features='sqrt'`, `min_samples_split=2`, `n_estimators=200`

---

## Hasil Model

| Metrik          | Train        | Test         |
| --------------- | ------------ | ------------ |
| R²              | 0.973        | 0.818        |
| MAE (skala USD) | \$7,213      | \$18,732     |
| R² CV Mean      | 0.979        | 0.854        |
| RMSLE (estimasi)| ~0.055       | **~0.152**   |

Prediksi pada data uji (`sample_submission.csv`) menghasilkan rentang harga **\$63,859 – \$441,382** dengan mean **\$174,962**, konsisten dengan distribusi data training.

---

## Feature Importance

Top 10 fitur paling berpengaruh terhadap prediksi harga berdasarkan Random Forest feature importance:

| Rank | Fitur         | Keterangan                                |
| ---- | ------------- | ----------------------------------------- |
| 1    | `total_sf`    | Total luas bangunan (fitur rekayasa)      |
| 2    | `GrLivArea`   | Luas area hidup di atas tanah             |
| 3    | `OverallQual` | Kualitas material & finishing keseluruhan |
| 4    | `house_age`   | Usia rumah saat terjual (fitur rekayasa)  |
| 5    | `GarageArea`  | Luas garasi                               |
| 6    | `total_bath`  | Total kamar mandi (fitur rekayasa)        |
| 7    | `LotArea`     | Luas lahan                                |
| 8    | `remod_age`   | Usia sejak renovasi terakhir              |
| 9    | `GarageCars`  | Kapasitas garasi (jumlah mobil)           |
| 10   | `TotRmsAbvGrd`| Total jumlah ruangan di atas tanah        |

Ketiga fitur rekayasa (`total_sf`, `house_age`, `total_bath`) masuk top 6 feature importance, mengkonfirmasi bahwa proses feature creation memberikan kontribusi nyata terhadap performa model.

---

## Tools & Libraries

| Kategori         | Tools                                              |
| ---------------- | -------------------------------------------------- |
| Data Processing  | Pandas, NumPy                                      |
| Visualisasi      | Matplotlib, Seaborn                                |
| Statistik        | SciPy (`kendalltau`, `spearmanr`)                  |
| Machine Learning | Scikit-Learn, XGBoost                              |
| Model Saving     | Pickle, JSON                                       |

---

## Author

**Muhammad Nabil Nufail Pribadi**
Hacktiv8 Data Science Bootcamp — Batch HCK-037
