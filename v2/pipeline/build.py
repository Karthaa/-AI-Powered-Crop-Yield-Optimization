"""Build data.json and model.json for the Harvest Lens dashboard.

Usage: python v2/pipeline/build.py crop_yield.csv <output folder>

Cleans the raw records, trains a gradient-boosted yield model with a
time-based holdout (train up to 2015, test 2016-2019), then refits on all
years and exports the trees as JSON so the browser can run predictions
without a server.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

SRC, OUT = sys.argv[1], sys.argv[2]
SEED = 42
FEATURES = ["enc_css", "enc_cs", "enc_c", "enc_cse", "rain", "rain_dev", "year"]
LABELS = {"enc_css": "Crop, state and season history", "enc_cs": "Crop and state history",
          "enc_c": "Crop", "enc_cse": "Crop and season history", "rain": "Annual rainfall",
          "rain_dev": "Rainfall vs the state's normal", "year": "Year (technology trend)"}
SMOOTH = 5  # shrink small groups towards the broader group


def load():
    d = pd.read_csv(SRC)
    for c in ["Crop", "Season", "State"]:
        d[c] = d[c].str.strip()
    d = d[(d.Area > 0) & (d.Crop_Year <= 2019)].copy()  # 2020 has only 37 rows
    n0 = len(d)
    d["y"] = d.Production / d.Area
    g = d.groupby(["Crop", "State", "Season"]).y
    med, cnt = g.transform("median"), g.transform("size")
    r = d.y / med
    bad = (d.Production <= 0) | ((cnt >= 3) & (med > 0) & ((r > 3) | (r < 1 / 3)))
    d = d[~bad].reset_index(drop=True)
    d["t"] = np.log(d.y)
    return d, n0, int(bad.sum())


def encoders(train):
    """Smoothed mean log-yield per group, each level shrunk towards the one above."""
    gm = train.t.mean()
    c = train.groupby("Crop").t.agg(["sum", "count"])
    enc_c = ((c["sum"] + SMOOTH * gm) / (c["count"] + SMOOTH)).to_dict()
    def level(keys, parent):
        a = train.groupby(keys).t.agg(["sum", "count"]).reset_index()
        pv = a.apply(parent, axis=1)
        a["v"] = (a["sum"] + SMOOTH * pv) / (a["count"] + SMOOTH)
        return {tuple(k): v for k, v in zip(a[keys].values.tolist(), a.v)}
    pc = lambda row: enc_c.get(row.Crop, gm)
    enc_cs = level(["Crop", "State"], pc)
    enc_cse = level(["Crop", "Season"], pc)
    enc_css = level(["Crop", "State", "Season"], lambda row: enc_cs.get((row.Crop, row.State), pc(row)))
    rain = train.groupby("State").Annual_Rainfall.mean().to_dict()
    return dict(gm=gm, c=enc_c, cs=enc_cs, cse=enc_cse, css=enc_css, rain=rain)


def featurize(df, e):
    c = df.Crop.map(e["c"]).fillna(e["gm"])
    cs = pd.Series([e["cs"].get((a, b)) for a, b in zip(df.Crop, df.State)], index=df.index).fillna(c)
    cse = pd.Series([e["cse"].get((a, b)) for a, b in zip(df.Crop, df.Season)], index=df.index).fillna(c)
    css = pd.Series([e["css"].get((a, b, s)) for a, b, s in zip(df.Crop, df.State, df.Season)], index=df.index).fillna(cs)
    rn = df.State.map(e["rain"]).fillna(df.Annual_Rainfall)
    return pd.DataFrame({"enc_css": css, "enc_cs": cs, "enc_c": c, "enc_cse": cse,
                         "rain": df.Annual_Rainfall, "rain_dev": df.Annual_Rainfall / rn - 1,
                         "year": df.Crop_Year})[FEATURES]


def oof_features(train):
    """Out-of-fold encodings so the trees never see a row's own target in its features."""
    X = pd.DataFrame(index=train.index, columns=FEATURES, dtype=float)
    for tr, va in KFold(5, shuffle=True, random_state=SEED).split(train):
        X.iloc[va] = featurize(train.iloc[va], encoders(train.iloc[tr])).values
    return X


def model():
    return GradientBoostingRegressor(n_estimators=250, max_depth=4, learning_rate=0.06,
                                     subsample=0.8, min_samples_leaf=20, random_state=SEED)


def metrics(df, pred_t):
    y, p = df.y.values, np.exp(pred_t)
    err = np.abs(p / y - 1)
    t = df.t.values
    r2 = 1 - ((t - pred_t) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    return {"within20": float((err <= 0.2).mean()), "mape_median": float(np.median(err)), "r2_log": float(r2), "n": int(len(df))}


d, n0, removed = load()

# 1) Honest evaluation: train on 1997-2015, test on 2016-2019
train, test = d[d.Crop_Year <= 2015], d[d.Crop_Year > 2015]
m = model().fit(oof_features(train), train.t)
e_tr = encoders(train)
X_te = featurize(test, e_tr)
p_te = m.predict(X_te)
ev = metrics(test, p_te)
res = test.t.values - p_te
band = [float(np.quantile(res, 0.1)), float(np.quantile(res, 0.9))]  # 80% of held-out errors fall inside
base = metrics(test, X_te.enc_css.values)  # baseline: historical average for the same crop, state and season
print("model", ev); print("baseline", base)

# 2) Final model on every year, exported for the browser
final = model().fit(oof_features(d), d.t)
e = encoders(d)
imp = sorted(zip(FEATURES, final.feature_importances_), key=lambda x: -x[1])

def tree_json(t):
    tr = t.tree_
    return [tr.feature.tolist(), [round(float(x), 6) for x in tr.threshold],
            tr.children_left.tolist(), tr.children_right.tolist(), [round(float(v[0][0]), 6) for v in tr.value]]

crops = sorted(d.Crop.unique()); seasons = sorted(d.Season.unique()); states = sorted(d.State.unique())
ci = {c: i for i, c in enumerate(crops)}; si = {c: i for i, c in enumerate(seasons)}; ti = {c: i for i, c in enumerate(states)}
model_json = {
    "features": FEATURES, "labels": LABELS,
    "init": float(final.init_.constant_[0][0]), "lr": final.learning_rate,
    "trees": [tree_json(est[0]) for est in final.estimators_],
    "enc": {"gm": e["gm"], "c": {ci[k]: v for k, v in e["c"].items()},
            "cs": {f"{ci[a]}|{ti[b]}": v for (a, b), v in e["cs"].items()},
            "cse": {f"{ci[a]}|{si[b]}": v for (a, b), v in e["cse"].items()},
            "css": {f"{ci[a]}|{ti[b]}|{si[s]}": v for (a, b, s), v in e["css"].items()},
            "rain": {ti[k]: v for k, v in e["rain"].items()}},
    "importance": [[f, float(v)] for f, v in imp],
    "band": band, "lastYear": int(d.Crop_Year.max()),
    "eval": {"train": "1997-2015", "test": "2016-2019", "model": ev, "baseline": base},
}
rows = [[ci[x.Crop], int(x.Crop_Year), si[x.Season], ti[x.State], round(float(x.Area)), round(float(x.Production)), round(float(x.Annual_Rainfall))] for x in d.itertuples()]
json.dump({"crops": crops, "seasons": seasons, "states": states, "removed": removed, "total": n0,
           "cols": ["crop", "year", "season", "state", "area_ha", "production", "rainfall_mm"], "rows": rows},
          open(f"{OUT}/data.json", "w"), separators=(",", ":"))
json.dump(model_json, open(f"{OUT}/model.json", "w"), separators=(",", ":"))
print(len(rows), removed, imp)
