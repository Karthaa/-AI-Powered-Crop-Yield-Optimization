# Harvest Lens (v2)

An interactive crop yield dashboard for India, rebuilt after this project placed **top 4 at Smart India Hackathon**. The original SIH submission (the Streamlit app in the repository root) is kept unchanged.

## What it does

- **Explore** 23 years (1997 to 2019) of state-level records for 55 crops: yield trend against the national line, state rankings, season mix, rainfall against yield, and the crop mix of each state. Every chart is linked: click a state bar, a scatter dot or a crop row and the whole dashboard follows.
- **Predict** next season's yield with a gradient-boosted model that runs in the browser. Set crop, state, season, expected rainfall and field size; get the expected harvest with a low and high end.
- **Show its work.** The model is scored on 2016 to 2019, years it never saw in training, against a plain historical-average baseline.

| Held-out test, 2016 to 2019 (4,124 records) | Model | Historical average |
|---|---|---|
| Predictions within 20% of actual | 60% | 49% |
| Median error | 15.6% | 20.4% |

## How the model works

`pipeline/build.py` cleans the CSV, then trains scikit-learn's `GradientBoostingRegressor` on log yield. Inputs are smoothed target encodings of crop, crop and state, crop and season, and crop, state and season history (computed out-of-fold to avoid leakage), plus annual rainfall, rainfall against the state's normal, and year. Unlike v1, it does not use production as an input, since yield is production divided by area.

The trained trees are exported to `model.json` (about 250 KB) and evaluated in plain JavaScript, so the site needs no server or API key.

Data cleaning: records with zero production, or a yield more than three times away from the median of the same crop, state and season, are set aside (473 of 19,652). Coconut is recorded in nuts, not tonnes.

## Run locally

`data.json` and `model.json` are generated, not committed. Build them once, then serve the folder:

```bash
pip install -r v2/pipeline/requirements.txt
python v2/pipeline/build.py crop_yield.csv v2
cd v2 && python -m http.server 8000   # open http://localhost:8000
```

## Deploy

`.github/workflows/pages.yml` rebuilds the data and model from the CSV and publishes the site to GitHub Pages on every push to `main` that touches it. Turn it on once under **Settings → Pages → Source: GitHub Actions**.

Security: static files only, no secrets or keys, a strict Content Security Policy (scripts only from the site itself), all page data inserted as escaped text, and the workflow runs with a read-only token and actions pinned to commit SHAs.

## Stack

HTML, CSS and vanilla JavaScript (no framework, no chart library), Python with pandas and scikit-learn for the pipeline.
