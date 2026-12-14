# Terra — Dust Storm Prediction in Iraq

**Live demo:** https://alizaid008.github.io/Hack2/

Track 1 of the Data & AI Hackathon (Environment & Climate Sustainability), College of AI, University of Baghdad.

We predict whether a dust storm is happening (`Dust_Storm`: 0 = stable, 1 = storm) from temperature, humidity, wind, pressure, vegetation (NDVI) and PM10 readings across five governorates.

## Result

| Model | Accuracy | F1 | 5-fold CV F1 |
|---|---|---|---|
| Logistic Regression | 100% | 1.000 | 0.987 |
| KNN (k=7) | 97.0% | 0.976 | 0.977 |
| **Random Forest, 400 trees (selected)** | **100%** | **1.000** | **0.991** |
| XGBoost | 100% | 1.000 | 0.989 |

Validation is an 80/20 stratified split, plus 5-fold cross-validation on all clean rows. The Random Forest (400 trees, max depth 8) has the best CV F1 and is also the model that runs in the browser demo, where you can watch all 400 trees vote and follow any single tree's questions. PM10 is by far the strongest signal (≈60% of feature importance), followed by wind speed and humidity.

## Files

| File | What it is |
|---|---|
| `dust_storm_prediction.ipynb` | Full notebook with outputs: cleaning, EDA, modelling, submission |
| `train.py` | Same pipeline as a plain script (`python train.py`) |
| `submission_track1.csv` | Final predictions for the test set (`Record_ID`, `Dust_Storm`); `predictions.csv` is the same file |
| `index.html` + `model.json` | Interactive page (bonus): live predictor with a per-reading explanation, governorate risk map, model comparison with confusion matrix, searchable table of the 100 test predictions |
| `iraq_dust_train.csv`, `iraq_dust_test.csv` | Original data |

## Cleaning

- **Governorate names:** 24 spellings (Arabic script, CAPS, lowercase, trailing spaces, `Dhi_Qar`) mapped to 5: Anbar, Baghdad, Basra, Dhi Qar, Nineveh.
- **Duplicates:** 12 duplicate rows dropped (512 → 500).
- **Impossible values → missing:** temperature outside −10…60 °C (we saw 210, 145, −45), humidity outside 0…100 % (185, 250, −10), wind above 150 km/h or negative (480, 620). Pressure, NDVI and PM10 were also range-checked.
- **Missing values:** filled with the median, learned on the training fold only.
- **Features:** month taken from `Date`; governorate one-hot encoded; numeric columns standardised with `StandardScaler`. `Record_ID` is not used as an input.

All preprocessing sits inside a scikit-learn `Pipeline`, so nothing from the validation data leaks into the fitted imputer or scaler.

## Run it

```bash
pip install pandas scikit-learn xgboost
python train.py
```

This writes `submission_track1.csv` and `model.json`.

## Team

Team Terra
