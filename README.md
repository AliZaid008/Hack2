# Terra — Dust Storm Prediction in Iraq

**Live demo:** https://alizaid008.github.io/Hack2/

Team **Terra** · Data & AI Hackathon, Track 1 (Environment & Climate Sustainability) · College of AI, University of Baghdad, with the Ministry of Youth and Sports.

Dust storms are getting more frequent in Iraq and green cover keeps shrinking; both hit public health, transport and farming. This project takes daily weather and vegetation readings from five governorates (Anbar, Baghdad, Basra, Dhi Qar, Nineveh) and predicts whether a dust storm is happening: `Dust_Storm = 1` means storm, `0` means stable weather.

---

## Results at a glance

| | Score |
|---|---|
| Selected model | Random Forest, 400 trees, max depth 8 |
| Validation accuracy (80/20 stratified split) | **100%** (37/37 stable, 63/63 storm) |
| Validation F1 | **1.000** |
| 5-fold cross-validated F1 | **0.991** |
| Synthetic stress test, 6,000 noisy rows | **87.6% accuracy, F1 0.903** |
| Test file predictions | 100 rows → 65 storm, 35 stable |

The validation score is perfect because this dataset separates very cleanly, mainly on PM10 (see the EDA section). It holds across all five cross-validation folds, so it is not a lucky split. To get a fairer idea of how the model would behave with real, imperfect sensors we also built a noisy stress test (section 6), where accuracy drops to a more realistic 87.6%.

---

## Repository contents

| File | What it is |
|---|---|
| `dust_storm_prediction.ipynb` | Main notebook with outputs: cleaning, EDA, model comparison, submission |
| `train.py` | Same pipeline as a plain script (`python train.py`) |
| `submission_track1.csv` | **Final predictions** for `iraq_dust_test.csv` — two columns: `Record_ID`, `Dust_Storm` |
| `predictions.csv` | Identical copy of the submission (the hackathon page uses this name) |
| `make_stress_test.py` | Builds the 6,000-row synthetic stress test |
| `stress_test_6000.csv` | The stress test file (synthetic, labelled) |
| `index.html`, `model.json`, `vendor/` | Interactive website (bonus). The trained forest is exported to `model.json` and runs in the browser |
| `iraq_dust_train.csv`, `iraq_dust_test.csv` | Original hackathon data |

---

## 1. Data

- **Train:** 512 rows, 10 columns including the target `Dust_Storm`.
- **Test:** 100 rows, same columns without the target.
- **Features:** `Temperature_C`, `Humidity_Pct`, `Wind_Speed_kmh`, `Pressure_hPa`, `NDVI_Index` (vegetation, 0 = bare land, 1 = dense cover), `PM10_ug_m3` (suspended dust), `Governorate`, `Date`.
- `Record_ID` is an identifier only and is never used as a model input.

Note: the guide names the dust column `PM10_ugm3`; the actual files use `PM10_ug_m3`, and the code follows the files.

---

## 2. Data cleaning

The data has deliberate errors in it. What we found and what we did:

| Problem | What we found | How we handled it |
|---|---|---|
| Governorate spelling | **24** spellings for 5 governorates: Arabic script (`بغداد`, `نينوى`, `الأنبار`, `البصرة`, `ذي قار`), CAPS, lowercase, trailing spaces, `Dhi_Qar` | Strip spaces, map Arabic to English, `_` → space, title case → **5 clean values** |
| Duplicate rows | **12** exact duplicates | Dropped (512 → **500** rows); repeated `Record_ID`s also dropped |
| Impossible temperature | 210 °C, 145 °C, −45 °C (7 values) | Outside −10…60 °C → set to missing |
| Impossible humidity | 185 %, 250 %, −10 % (6 values) | Outside 0…100 % → set to missing |
| Impossible wind speed | 480 and 620 km/h (7 values) | Outside 0…150 km/h → set to missing |
| Pressure, NDVI, PM10 | Range-checked (950–1050 hPa, 0–1, 0–3000 µg/m³) | No violations found |
| Missing values | 20–22 per numeric column, 129 in total | Filled with the **median**, learned on training data only |

The same rules run on the test file and on any file uploaded on the website.

---

## 3. Exploratory analysis — what the data says

- **PM10 is the clearest signal.** Median PM10 is **752 µg/m³** on storm days and **174 µg/m³** on stable days, about 4.3× lower. Below roughly 300 µg/m³ almost every day is stable.
- **Wind and dryness matter.** Median wind is 29 km/h on storm days vs 19 km/h on stable days; humidity drops from 33 % to 23 %.
- **Vegetation protects.** Median NDVI is 0.17 on storm days vs 0.27 on stable days. In the PM10-vs-NDVI scatter the storm cluster sits in the low-vegetation, high-dust corner.
- **Geography:** Dhi Qar (96 % storm days) and Anbar (96 %) are the most exposed, Basra (55 %) and Baghdad (49 %) are in the middle, and Nineveh in the north, with the greenest cover (median NDVI 0.34), has only 21 %.
- **Season:** April–June has the highest storm rate (74–82 %), November the lowest (38 %).
- **Class balance:** 314 storm vs 186 stable after cleaning (63 / 37 %). Mildly imbalanced, so the split is stratified and we report F1, not just accuracy.

All of this is charted on the website (Data page).

---

## 4. Features and preprocessing

| Step | Detail |
|---|---|
| Numeric features | The six readings above |
| Date → `Month` | Extracted to capture seasonality |
| Governorate | **One-hot encoded** (5 columns) |
| Missing values | `SimpleImputer(strategy="median")` |
| Scaling | `StandardScaler` on all numeric columns |

Everything sits inside a scikit-learn `Pipeline` + `ColumnTransformer`, so the imputer and scaler are fitted **only on the training part** of each split or fold. Nothing from the validation data leaks into training.

---

## 5. Models and evaluation

80/20 **stratified** train/validation split (`random_state=42`) plus **5-fold stratified cross-validation** on all 500 clean rows.

| Model | Settings | Accuracy | F1 | 5-fold CV F1 |
|---|---|---|---|---|
| Logistic Regression | `max_iter=2000` | 100 % | 1.000 | 0.987 |
| KNN | `k=7` | 97.0 % | 0.976 | 0.977 |
| **Random Forest (selected)** | **400 trees, `max_depth=8`** | **100 %** | **1.000** | **0.991** |
| XGBoost | 300 trees, depth 4, lr 0.05 | 100 % | 1.000 | 0.989 |

**Why Random Forest:** highest cross-validated F1, no linearity assumptions, robust to the leftover noise in the readings, and easy to explain. On the website you can watch all 400 trees vote and follow the questions any single tree asks.

**Feature importance:** PM10 61 %, wind speed 13 %, humidity 8 %, NDVI 5 %, temperature 5 %, everything else under 3 %.

**Confusion matrix (validation, 100 rows):**

| | Predicted stable | Predicted storm |
|---|---|---|
| **Actually stable** | 37 | 0 |
| **Actually storm** | 0 | 63 |

---

## 6. Stress test (synthetic, 6,000 rows)

A perfect score on 100 validation rows says little about real deployment, so `make_stress_test.py` builds a harder file:

- 6,000 rows sampled from the cleaned training data, keeping their true labels
- Gaussian sensor noise: PM10 ±180, wind ±7 km/h, humidity ±6 %, temperature ±3 °C, pressure ±3 hPa, NDVI ±0.06
- 3 % missing values per column, some impossible readings (210 °C, 620 km/h) and mixed governorate spellings

**Result: 87.6 % accuracy, F1 0.903** — 3,474 storms caught, 271 missed, 474 false alarms.

This file is **synthetic** and is labelled as such everywhere. It checks how the model copes with noisy sensors; it is not new real-world data and is not used for training or model selection.

---

## 7. Final submission

`submission_track1.csv` comes from the selected model refit on all 500 clean rows and applied to the cleaned `iraq_dust_test.csv`:

```
Record_ID,Dust_Storm
IRQ-1501,0
IRQ-1502,1
...
```

100 rows: **65** predicted storms, **35** predicted stable. 85 of the 100 predictions have a probability above 90 % or below 10 %.

---

## 8. Interactive website (bonus)

**https://alizaid008.github.io/Hack2/** — static site on GitHub Pages. No server: the Random Forest runs in JavaScript from `model.json`.

| Page | What it does |
|---|---|
| Overview | Key scores, strongest signals, riskiest governorates |
| Test results | All 100 test predictions with probability, searchable and filterable |
| Predict | Sliders for every reading plus ready-made scenarios; live probability, a "why this prediction?" breakdown, a grid of all **400 trees voting**, and the decision path of any tree you click |
| Upload | Score any CSV in the browser. It gets the same cleaning; if it has labels you get accuracy, F1 and a confusion breakdown. Includes the 6,000-row stress test and a download of the predictions |
| Map | Storm rate per governorate on a map of Iraq |
| Data | 8 charts: storm rate by governorate and month, feature importance, PM10 vs NDVI, PM10 distribution, storm-day profile, cleaning fixes, test predictions per governorate |
| Models | Model comparison and confusion matrix |
| Method | The four-step pipeline and the cleaning log |

Arabic / English toggle with full right-to-left layout, and it works on phones.

---

## How to run

```bash
pip install pandas numpy scikit-learn xgboost
python train.py              # cleaning, model comparison, submission_track1.csv, model.json
python make_stress_test.py   # rebuilds stress_test_6000.csv
```

Or open `dust_storm_prediction.ipynb` in Jupyter / Google Colab and run all cells.

To view the site locally: `python -m http.server`, then open `http://localhost:8000`.

---

## Team Terra

College of AI, University of Baghdad.
