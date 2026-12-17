# The Case of the Silent Sliders
**Spotify user retention: EDA, root cause analysis and a Streamlit app**

App Link- https://patralii-spotify-retention-analysis-app-wqkegc.streamlit.app/

## 1. Executive Summary

26.8% of users (5,359 of 20,001) were not retained after 30 days. The usual suspects, city and plan, do not explain it on their own. The warning signs are quieter: users stop short of building anything (no playlist adds) and skip a lot.

| Headline | Number |
|---|---|
| Churn with zero playlist adds vs one or more | **76.1% vs 12.4%** |
| Churn in the top skip-rate decile (skip rate about 55% and above) | **87.8%** |
| Established Premium: share of users vs share of churners | **27.8% vs 49.4%** |
| Median daily listening, churned vs retained | **3.0 h vs 1.8 h** |
| Logistic regression, test AUC | **0.955** |

**Recommendation:** flag users with zero playlist adds or a top-decile skip rate, start with established Premium subscribers, and A/B test a personalised win-back nudge before scaling.

**Read this before acting:** behaviour and churn are measured in overlapping 30-day windows. These results show strong association, not proven early warning or cause.

## 2. Business Problem

About one in four users does not stay active for the next 30 days. A dashboard built around listening hours would miss this, because churned users listen *more* than retained users.

The business needs to know:
- Who is leaving?
- What do they do differently?
- Can they be identified early enough to act?

## 3. Objectives & Research Questions

**Objectives**
1. Locate where churn is concentrated.
2. Test plausible causes and eliminate the weak ones.
3. Turn the findings into an alert rule and an experiment to test it.

**Research questions**

| ID | Question |
|---|---|
| H1 | Do some cities or city tiers churn more? |
| H2 | Do Premium users churn more, even after accounting for tenure? |
| H3 | Does churn change with account age? |
| H4 | Are heavy listeners more loyal? |
| H5 | Is low playlist curation linked to churn? |
| H6 | Is heavy skipping linked to churn? |
| H7 | Is low search activity linked to churn? |

## 4. Dataset Overview

A sample of 20,001 users, drawn from an original set of 100,000. It is stratified by retention, plan and tenure (new or established), using seed 42.

| File | Columns (all keyed on `user_id`) |
|---|---|
| `data/users.csv` | `city`, `city_tier`, `signup_date`, `account_age_days`, `subscription_type`, `retained_30_days` |
| `data/listening_activity.csv` | `avg_daily_listening_hours`, `skip_rate_pct` |
| `data/engagement_metrics.csv` | `playlist_adds_last_30d`, `search_queries_last_30d` |

**Target:** `churned = 1 - retained_30_days`

**Mix:** Free 45.2%, Premium 40.8%, Family 14.1%. There are 18 cities across two tiers, and 67.9% of accounts are at least one year old.

**Data quality issues found**

| Issue | Rows affected | Treatment |
|---|---|---|
| Missing account age | 902 | Recomputed from `signup_date` |
| Account age disagreeing with `signup_date` | 291 | Recomputed from `signup_date` |
| Listening hours above 24 | 192 | Set to missing, then median filled |
| Skip rate below 0 or above 100 | 94 | Set to missing, then median filled |
| Blank skip rate (before the fix above) | 983 | Median filled |
| Blank listening hours (before the fix above) | 911 | Median filled |
| Blank playlist adds | 606 | Median filled |
| Blank search queries | 566 | Median filled |

## 5. Methodology – What We Did

1. **Framed the investigation:** 30-day retention as the north star, a metric tree and seven hypotheses.
2. **Merged the three tables** with one-to-one left joins and a row count check.
3. **Audited quality:** missing, impossible and inconsistent values. Churn did not differ significantly between rows with and without blanks (all p > 0.05).
4. **Cleaned without clipping:** impossible values became missing. No rows were dropped. Charts on the shape of skip rate and listening hours use measured values only.
5. **Engineered features:** tenure group, plan group, segment, zero-adds flag, skip deciles and behaviour bands.
6. **Explored the data:** distributions, churned vs retained comparisons (Mann-Whitney, AUC) and Spearman correlations.
7. **Tested the hypotheses:** chi-square with Cramer's V, segment cuts and a split of plan by tenure.
8. **Modelled churn:** logistic regression for odds ratios, a 75/25 stratified split for scoring, and feature group removal to rank importance.
9. **Separated plan from behaviour:** direct standardisation on zero-adds status and skip band.
10. **Designed the action:** compared alert rules on precision, recall and lift, then sized an A/B test.

## 6. Results & Key Findings

### 6.1 Curation is a cliff
Users with zero playlist adds are 22.6% of the base and 64.1% of all churners. Their churn is 76.1%, against 12.4% for everyone else. In the model, the zero-adds flag has an odds ratio of 19.0.

### 6.2 Skipping is a steepening slope

| Skip-rate group | Churn |
|---|---|
| Deciles 1 to 5 (average) | 7.1% |
| Decile 9 | 54.5% |
| Decile 10 | 87.8% |

The two signals compound. Churn is 1.6% for users who add playlists and skip under 20%, and 99.5% for users with zero adds who skip 60% or more.

### 6.3 Risk is concentrated

| Segment | Share of users | Churn rate | Share of churners |
|---|---|---|---|
| Established Premium | 27.8% | 47.6% | 49.4% |
| Established Free/Family | 40.1% | 24.8% | 37.2% |
| New Free/Family | 19.1% | 10.8% | 7.7% |
| New Premium | 13.0% | 11.7% | 5.7% |

"Established" means an account age of 365 days or more.

### 6.4 Plan matters only together with tenure
New Premium and new Free users churn at similar rates (11.7% and 10.6%). Established Premium users churn at 47.6%, against 24.7% for established Free.

The gap between established Premium and established non-Premium is 23.0 points. Comparing users with the same zero-adds status and skip band reduces it to 12.1 points. About half of the gap therefore remains unexplained.

### 6.5 More listening does not mean more loyalty
Churn rises from 11% among the lightest listeners to 97% among the heaviest. Listening hours still predicts churn after controlling for other variables (odds ratio 2.44 per standard deviation).

### 6.6 Geography and search add little
- City tier (p = 0.132) and city (p = 0.102) show no significant link with churn.
- Removing search queries or city tier from the model leaves test AUC practically unchanged.

### 6.7 Model performance
Test AUC is 0.955 and accuracy is 90.7%, against a 73.2% baseline that predicts everyone stays. Removing playlist curation costs the most AUC (0.049), followed by skip rate (0.044).

## 7. Expected vs Actual

| Expected | Actual | Verdict |
|---|---|---|
| Some cities or tiers churn more | No statistically significant difference | Ruled out |
| Premium users are more loyal, or Premium itself drives churn | No difference for new users; a large gap for established users | Depends on tenure |
| Churn changes with account age | Flat at 10.0% to 11.7% in year one, then rises to 43.2% after three years | Confirmed |
| Heavy listeners stay | Heavy listeners churn far more | Reversed |
| Fewer playlist adds means more churn | Sharp cliff at zero adds | Confirmed |
| More skipping means more churn | Rises at every decile | Confirmed |
| Low search activity signals churn | Very weak signal on its own | Mostly ruled out |
| "Zero adds and 5 or fewer searches" identifies Silent Sliders | 79.3% precision, but catches only 9.8% of churners | Too narrow |

## 8. Business Recommendations – What Should We Do?

### 8.1 Build a Lapsed Curation Alert
**Trigger:** zero playlist adds in the last 30 days, **or** a skip rate in the top decile.

| Rule | Users flagged | Precision | Recall | Lift |
|---|---|---|---|---|
| Zero adds only | 22.6% | 76.1% | 64.1% | 2.8x |
| Zero adds or top skip decile | 26.7% | 75.7% | 75.4% | 2.8x |
| Same rule, established Premium only | 10.8% | 89.5% | 36.1% | 3.3x |

### 8.2 Start focused, then widen
1. Flag established Premium users first (2,163 in this sample).
2. Send a personalised nudge, such as a "pick up where you left off" playlist.
3. Cap it at one intervention per user per 30 days and monitor opt-outs.
4. Widen to all flagged users only if the test shows a real effect.

### 8.3 Run an A/B test
Randomly split flagged users into nudge and control groups for at least 30 days. Baseline churn in the target group is 89.5% (two-sided test, alpha 0.05, power 0.80).

| Churn reduction to detect | Users per group | Total |
|---|---|---|
| 3 points | 1,841 | 3,682 |
| 5 points | 706 | 1,412 |
| 10 points | 202 | 404 |

**Primary metric:** 30-day retention. **Guardrail:** opt-out rate.

### 8.4 Fix what the dashboard watches
Track playlist adds and skip rate beside listening hours.

### 8.5 Research the Premium gap
Interview or survey established Premium users about price, perceived value and experience. These are leads to investigate, not findings.

## 9. Limitations & Assumptions

- **Overlapping windows:** a user who has already decided to leave may stop adding playlists and skip more. The signals could be symptoms, and the high AUC could overstate real predictive power.
- **Snapshot data:** there is no weekly history, so changes in one user's behaviour cannot be tracked.
- **Survivorship:** older accounts are those that survived earlier periods. Tenure should not be read as a cause.
- **Sample:** results come from 20,001 users. Small subgroups are noisier than in the full data.
- **Snapshot date:** assumed to be the latest signup date plus one day (24 June 2026). It matches 98.5% of stored ages.
- **Median imputation:** it assumes blanks are unrelated to the true values. Medians were also computed before the train/test split, which is a minor source of leakage.
- **Premium decomposition:** it controls only for zero-adds status and skip band, not listening hours or search.
- **Known gap in the alert:** a churned user with at least one playlist add and a high but below-top-decile skip rate is not flagged. The notebook's Profile C (1 add, 41% skip rate) is such a case, although its text says the skip tripwire catches it.
- **Untested intervention:** the nudge's effect on retention is unknown until the A/B test runs.

## 10. Technical Details & Reproducibility

**Stack:** Python, pandas, NumPy, SciPy, statsmodels, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter.

**Project structure**
```
silent_sliders_project/
├── app.py                        # Streamlit insights app
├── silent_sliders_eda_rca.ipynb  # Full analysis with saved outputs
├── make_sample.py                # Sampling script (optional)
├── requirements.txt
├── README.md
├── assets/                       # logo.png, icon.png
└── data/                         # users, listening_activity, engagement_metrics (CSV)
```

**Reproducibility notes**
- Random seed is 42 for the sample and the train/test split.
- `requirements.txt` sets minimum versions, not exact pins, so small differences are possible across environments.
- `make_sample.py` needs the original 100,000-user CSVs in `full_data/`, which are not included.
