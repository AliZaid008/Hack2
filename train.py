"""
Canopy - Iraq dust storm prediction (Track 1)
Cleans the data, compares several classifiers, writes submission_track1.csv
and exports the chosen model to web/model.json for the interactive page.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

SEED = 42
NUM = ["Temperature_C", "Humidity_Pct", "Wind_Speed_kmh", "Pressure_hPa", "NDVI_Index", "PM10_ug_m3"]
CAT = ["Governorate"]
GOVS = ["Anbar", "Baghdad", "Basra", "Dhi Qar", "Nineveh"]

# physically sensible ranges; anything outside becomes NaN and gets imputed later
VALID = {
    "Temperature_C": (-10, 60),
    "Humidity_Pct": (0, 100),
    "Wind_Speed_kmh": (0, 150),
    "Pressure_hPa": (950, 1050),
    "NDVI_Index": (0, 1),
    "PM10_ug_m3": (0, 3000),
}

AR_NAMES = {"بغداد": "Baghdad", "نينوى": "Nineveh", "الأنبار": "Anbar",
            "البصرة": "Basra", "ذي قار": "Dhi Qar"}


def load(path):
    return pd.read_csv(path)


def clean_gov(s):
    s = str(s).strip()
    if s in AR_NAMES:
        return AR_NAMES[s]
    s = s.replace("_", " ").lower()
    return " ".join(w.capitalize() for w in s.split())


def clean(df, report=None):
    df = df.copy()
    df["Governorate"] = df["Governorate"].map(clean_gov)
    for col, (lo, hi) in VALID.items():
        bad = ~df[col].between(lo, hi) & df[col].notna()
        if report is not None:
            report[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    df["Month"] = pd.to_datetime(df["Date"]).dt.month
    return df


# ---------- data ----------
train_raw = load("iraq_dust_train.csv")
test_raw = load("iraq_dust_test.csv")

stats = {"rows_raw": len(train_raw)}
stats["missing_before"] = {c: int(train_raw[c].isna().sum()) for c in NUM}
stats["gov_spellings_before"] = int(train_raw["Governorate"].nunique())

outliers = {}
train = clean(train_raw, outliers)
stats["outliers_set_to_nan"] = outliers
stats["duplicates_removed"] = int(train.duplicated().sum())
train = train.drop_duplicates().reset_index(drop=True)
# same Record_ID with different content would also be a duplicate record
train = train.drop_duplicates(subset="Record_ID", keep="first").reset_index(drop=True)
stats["rows_clean"] = len(train)
stats["gov_spellings_after"] = sorted(train["Governorate"].unique().tolist())
stats["class_balance"] = train["Dust_Storm"].value_counts().sort_index().to_dict()

test = clean(test_raw)

FEATURES = NUM + ["Month"] + CAT
X, y = train[FEATURES], train["Dust_Storm"].astype(int)

# imputer + scaler + encoder live inside the pipeline, so they are fit on the
# training split only (no leakage into validation)
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), NUM + ["Month"]),
    ("cat", OneHotEncoder(categories=[GOVS], handle_unknown="ignore"), CAT),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8,
                                            random_state=SEED),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9,
                             random_state=SEED, eval_metric="logloss"),
}

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

results = []
for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_va)
    cv_f1 = cross_val_score(Pipeline([("prep", prep), ("clf", clf)]), X, y,
                            cv=cv, scoring="f1").mean()
    results.append({
        "model": name,
        "accuracy": round(accuracy_score(y_va, pred), 4),
        "f1": round(f1_score(y_va, pred), 4),
        "cv_f1": round(cv_f1, 4),
        "confusion": confusion_matrix(y_va, pred).tolist(),
    })
    print(f"{name:20s} acc={results[-1]['accuracy']:.3f}  f1={results[-1]['f1']:.3f}  cv_f1={cv_f1:.3f}")

best = max(results, key=lambda r: (r["cv_f1"], r["f1"]))
print("\nBest:", best["model"])

# ---------- final fit on all training data + submission ----------
final = Pipeline([("prep", prep), ("clf", models[best["model"]])])
final.fit(X, y)
sub = pd.DataFrame({"Record_ID": test["Record_ID"],
                    "Dust_Storm": final.predict(test[FEATURES]).astype(int)})
sub.to_csv("submission_track1.csv", index=False)
print("submission_track1.csv:", sub.shape, sub["Dust_Storm"].value_counts().to_dict())

# ---------- export for the web page ----------
# The page runs a Random Forest in the browser (pure JS tree walk). If the RF
# is not the best model we still export it, and say so on the page.
rf = Pipeline([("prep", prep), ("clf", models["Random Forest"])]).fit(X, y)
p = rf.named_steps["prep"]
num_pipe = p.named_transformers_["num"]
trees = []
for est in rf.named_steps["clf"].estimators_:
    t = est.tree_
    trees.append({
        "l": t.children_left.tolist(), "r": t.children_right.tolist(),
        "f": t.feature.tolist(), "t": [round(v, 6) for v in t.threshold.tolist()],
        "v": [round(float(v[0][1] / v[0].sum()), 4) for v in t.value],
    })
importances = dict(zip(NUM + ["Month"] + [f"Gov_{g}" for g in GOVS],
                       rf.named_steps["clf"].feature_importances_.round(4).tolist()))

eda = train.groupby("Governorate").agg(
    storms=("Dust_Storm", "mean"), pm10=("PM10_ug_m3", "median"),
    ndvi=("NDVI_Index", "median"), n=("Dust_Storm", "size")).round(3)
by_month = train.groupby("Month")["Dust_Storm"].mean().round(3)
scatter = train[["NDVI_Index", "PM10_ug_m3", "Dust_Storm"]].dropna().sample(
    frac=1, random_state=SEED).values.round(3).tolist()

export = {
    "num_features": NUM + ["Month"],
    "medians": num_pipe.named_steps["imp"].statistics_.round(4).tolist(),
    "mean": num_pipe.named_steps["sc"].mean_.round(6).tolist(),
    "scale": num_pipe.named_steps["sc"].scale_.round(6).tolist(),
    "govs": GOVS,
    "trees": trees,
    "results": results,
    "best": best["model"],
    "stats": stats,
    "importances": importances,
    "eda": {"by_gov": eda.reset_index().to_dict(orient="records"),
            "by_month": by_month.to_dict(),
            "scatter": scatter},
    "test_preds": [[r.Record_ID, r.Governorate, r.Date, round(float(p), 3), int(p >= 0.5),
                    None if pd.isna(r.PM10_ug_m3) else float(r.PM10_ug_m3)]
                   for r, p in zip(test.itertuples(), final.predict_proba(test[FEATURES])[:, 1])],
    "profile": {c: [round(float(train.loc[train.Dust_Storm == k, c].median()), 3) for k in (0, 1)]
                for c in NUM},
    "pm10_hist": {"edges": list(range(0, 1300, 100)),
                  "stable": np.histogram(train.loc[train.Dust_Storm == 0, "PM10_ug_m3"].dropna(), bins=range(0, 1300, 100))[0].tolist(),
                  "storm": np.histogram(train.loc[train.Dust_Storm == 1, "PM10_ug_m3"].dropna(), bins=range(0, 1300, 100))[0].tolist()},
    "submission_counts": sub["Dust_Storm"].value_counts().sort_index().to_dict(),
}
with open("model.json", "w") as f:
    json.dump(export, f, separators=(",", ":"), default=int)
print("model.json written")
