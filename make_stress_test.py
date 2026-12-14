"""
Builds stress_test_6000.csv: a synthetic test file made from the cleaned
training rows with sensor noise added, plus the same kinds of mess the real
files had (mixed governorate spellings, missing values, impossible readings).
Labels come from the original rows. This is a robustness check, not new
real-world data.
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
df = pd.read_csv("iraq_dust_train.csv").drop_duplicates()
df = df[df["Temperature_C"].between(-10, 60) | df["Temperature_C"].isna()]
base = df.sample(6000, replace=True, random_state=7).reset_index(drop=True)
noise = {"Temperature_C": 3, "Humidity_Pct": 6, "Wind_Speed_kmh": 7,
         "Pressure_hPa": 3, "NDVI_Index": .06, "PM10_ug_m3": 180}
for c, s in noise.items():
    base[c] = (base[c] + rng.normal(0, s, len(base))).round(3 if c == "NDVI_Index" else 1)
base["NDVI_Index"] = base["NDVI_Index"].clip(0, 1)
base["PM10_ug_m3"] = base["PM10_ug_m3"].clip(lower=20)
spell = {"Baghdad": ["Baghdad", "BAGHDAD", "baghdad", "بغداد", "Baghdad "],
         "Anbar": ["Anbar", "ANBAR", "الأنبار"], "Basra": ["Basra", "basra", "البصرة"],
         "Dhi Qar": ["Dhi Qar", "Dhi_Qar", "ذي قار"], "Nineveh": ["Nineveh", "NINEVEH", "نينوى"]}
g = base["Governorate"].str.strip()
ar = {"بغداد": "Baghdad", "نينوى": "Nineveh", "الأنبار": "Anbar", "البصرة": "Basra", "ذي قار": "Dhi Qar"}
g = g.map(lambda s: ar.get(s, " ".join(w.capitalize() for w in s.replace("_", " ").lower().split())))
base["Governorate"] = [rng.choice(spell[x]) for x in g]
for c in noise:  # 3% missing per column
    base.loc[rng.random(len(base)) < .03, c] = np.nan
base.loc[rng.random(len(base)) < .005, "Temperature_C"] = 210.0
base.loc[rng.random(len(base)) < .005, "Wind_Speed_kmh"] = 620.0
base["Record_ID"] = [f"SYN-{i:05d}" for i in range(1, len(base) + 1)]
base.to_csv("stress_test_6000.csv", index=False)
print(base.shape, base["Dust_Storm"].value_counts().to_dict())
