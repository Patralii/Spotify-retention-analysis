# The Case of the Silent Sliders (EDA + Root Cause Analysis + Streamlit app)

Spotify retention investigation on a 20,000-user dataset: why do users go quiet, and who is at risk?

## Run the Streamlit app
```bash
pip install -r requirements.txt
streamlit run app.py
```
If the sidebar widgets look light in your browser: `streamlit run app.py --theme.base dark`

The app has 6 pages: Overview, Data Quality, EDA, Root Cause, Segments, Action Plan.
Filters in the sidebar (plan, city tier, tenure) apply to the Overview and EDA pages.
Every number is computed from the data when the app runs.

## Run the notebook
```bash
jupyter notebook silent_sliders_eda_rca.ipynb     # then Run All
```
The notebook walks through the same analysis step by step, with beginner-friendly comments and Markdown explanations.

## Folder
```
silent_sliders_project/
  app.py                         Streamlit insights app (forest palette)
  silent_sliders_eda_rca.ipynb   full EDA + root cause analysis (outputs saved inside)
  data/                          users.csv, listening_activity.csv, engagement_metrics.csv (20,000-user sample)
  assets/                        logo.png, icon.png
  make_sample.py                 how the sample was drawn from the original 100k (optional)
  requirements.txt
  README.md
```

## Analysis flow
1. Investigation design (north star, metric tree, hypotheses H1 to H7)
2. Load and merge
3. Data quality audit
4. Cleaning and feature engineering
5. EDA (univariate, bivariate, correlations)
6. Root cause analysis (hypothesis tests, model, segments, 5 Whys, human cost)
7. Recommendation (alert rules, A/B sizing, risks)
8. Executive summary

## Cleaning rules (same in the notebook and the app)
- Account age is rebuilt from signup_date (snapshot = latest signup + 1 day).
- Skip rates outside 0 to 100 and listening hours above 24 are treated as missing, then filled with the median. They are never clipped.
- Charts about shapes (skip deciles, skip bands, listening bands) use measured values only.
