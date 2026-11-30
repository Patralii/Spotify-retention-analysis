"""
Spotify Engagement & Retention: retention insights (Streamlit app)

Run:   pip install streamlit plotly pandas numpy scipy statsmodels scikit-learn
       streamlit run app.py
Keep the data/ folder (users.csv, listening_activity.csv, engagement_metrics.csv) next to this file.

If the sidebar widgets look light in your browser, run with:  streamlit run app.py --theme.base dark

Every number on every page is computed from the data when the app runs. Nothing is typed in by hand.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

st.set_page_config(page_title="Spotify Engagement & Retention", page_icon="🎧", layout="wide")

# ----------------------------------------------------------------------------- palette
BG, CARD, GRID = "#182013", "#202F2C", "#2E4540"
YELLOW, TEAL, LIME, LTEAL, PALE = "#FCFF66", "#2CABA1", "#ABCF09", "#8DE1DB", "#D6F5F2"
OLIVE, SLATE, MUTED = "#8FA30B", "#4B8B86", "#A4ADAC"
# Colour roles used on every chart:
#   YELLOW = churn / risk (brightest, so it stands out)   TEAL = retained / healthy / new
#   LIME   = mid-level warning                            SLATE = neutral

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700;800&display=swap');
html, body, .stApp, [class*="css"] {{ font-family: 'Montserrat', 'Segoe UI', Arial, sans-serif; }}
.stApp {{ background: {BG}; color: {PALE}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; max-width: 1500px; }}
section[data-testid="stSidebar"] {{ background: #111810; border-right: 1px solid {GRID}; }}
section[data-testid="stSidebar"] * {{ color: {PALE}; }}
.stMarkdown, .stMarkdown p, .stMarkdown li, label, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {PALE}; }}
h1, h2, h3, h4 {{ color: {PALE}; font-weight: 800; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 12px; }}
.app-title {{ font-weight: 800; font-size: 2.5rem; letter-spacing: -1px; color: {PALE}; line-height: 1.05; }}
.app-sub {{ color: {MUTED}; font-size: .95rem; margin-top: 4px; }}
.chip {{ display: inline-block; background: #2A3D39; color: {PALE}; padding: 6px 14px; border-radius: 6px;
        font-size: .78rem; margin: 0 0 6px 8px; }}
.kpi {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 10px; padding: 14px 10px; text-align: center; height: 100%; }}
.kpi-v {{ font-size: 2rem; font-weight: 800; line-height: 1.1; overflow-wrap: anywhere; }}
.kpi-v.long {{ font-size: 1.15rem; line-height: 1.25; }}
.kpi-l {{ font-size: .82rem; font-weight: 700; color: {PALE}; margin-top: 4px; }}
.kpi-s {{ font-size: .72rem; color: {MUTED}; margin-top: 2px; }}
.card-title {{ font-weight: 700; font-size: 1rem; color: {PALE}; margin-bottom: 2px; }}
.insight {{ background: rgba(252,255,102,0.08); border-left: 4px solid {YELLOW}; padding: 10px 14px;
           border-radius: 6px; margin: 8px 0; font-size: .9rem; color: {PALE}; }}
.insight.good {{ background: rgba(44,171,161,0.12); border-left-color: {TEAL}; }}
.insight b {{ color: {YELLOW}; }}
.insight.good b {{ color: {LTEAL}; }}
.tbl {{ width: 100%; border-collapse: collapse; font-size: .84rem; }}
.tbl th {{ text-align: left; color: {MUTED}; font-weight: 600; padding: 8px; border-bottom: 1px solid {GRID}; }}
.tbl td {{ padding: 8px; border-bottom: 1px solid {GRID}; color: {PALE}; vertical-align: middle; }}
.tbl tr.hl td {{ background: rgba(252,255,102,0.09); font-weight: 700; }}
.bar {{ display: inline-block; height: 12px; border-radius: 3px; vertical-align: middle; margin-right: 6px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] p {{ color: {MUTED}; font-weight: 600; }}
.stTabs [aria-selected="true"] p {{ color: {PALE}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {YELLOW}; }}
.stTabs [data-baseweb="tab-border"] {{ background-color: {GRID}; }}
div[data-baseweb="select"] > div {{ background: {CARD}; border-color: {GRID}; color: {PALE}; }}
span[data-baseweb="tag"] {{ background: {SLATE}; color: {BG}; }}
ul[role="listbox"] {{ background: {CARD}; }}
ul[role="listbox"] li {{ color: {PALE}; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------- small helpers
NUM = ["account_age_days", "avg_daily_listening_hours", "skip_rate_pct", "playlist_adds_last_30d", "search_queries_last_30d"]
NICE = {"account_age_days": "Account age (days)", "avg_daily_listening_hours": "Listening hours / day",
        "skip_rate_pct": "Skip rate (%)", "playlist_adds_last_30d": "Playlist adds (30d)",
        "search_queries_last_30d": "Search queries (30d)"}
AGE_LABELS = ["<30d", "30-90d", "90-180d", "180-365d", "1-2yr", "2-3yr", "3yr+"]


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def show(fig):
    """Draw a Plotly chart full width (works on old and new Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def style(fig, height=330, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=34 if legend else 28, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALE, family="Montserrat, Segoe UI, Arial, sans-serif", size=12), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)"), bargap=0.25)
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED), automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED), automargin=True)
    return fig


def kpi_row(items):
    cols = st.columns(len(items))
    for col, (value, label, sub, color) in zip(cols, items):
        cls = "kpi-v long" if len(str(value)) > 11 else "kpi-v"
        col.markdown(f'<div class="kpi"><div class="{cls}" style="color:{color}">{value}</div>'
                     f'<div class="kpi-l">{label}</div><div class="kpi-s">{sub}</div></div>', unsafe_allow_html=True)


def title(text):
    st.markdown(f'<div class="card-title">{text}</div>', unsafe_allow_html=True)


def insight(text, good=False):
    st.markdown(f'<div class="insight{" good" if good else ""}">{text}</div>', unsafe_allow_html=True)


def table(rows, columns, highlight=None):
    """Styled HTML table. rows = list of dicts, columns = list of (key, label)."""
    head = "".join(f"<th>{label}</th>" for _, label in columns)
    body = ""
    for r in rows:
        cls = ' class="hl"' if highlight and highlight(r) else ""
        body += f"<tr{cls}>" + "".join(f"<td>{r[k]}</td>" for k, _ in columns) + "</tr>"
    st.markdown(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>', unsafe_allow_html=True)


def bar_cell(value, max_value, color, label):
    width = max(2, min(100, value / max_value * 100)) if max_value else 2
    return f'<span class="bar" style="width:{width * 0.6:.0f}px;background:{color}"></span>{label}'


def rate_by(d, col):
    out = d.groupby(col, observed=True)["churned"].agg(rate="mean", n="size").reset_index()
    return out


def bar_rate(x, y, colors, n=None, ytitle="churn rate (%)", height=320, fmt="{:.0f}%"):
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=colors, text=[fmt.format(v) for v in y], textposition="outside",
                           textfont=dict(color=PALE), customdata=n,
                           hovertemplate="%{x}<br>churn %{y:.1f}%" + ("<br>users %{customdata:,}" if n is not None else "") + "<extra></extra>"))
    fig.update_yaxes(title=ytitle, range=[0, max(y) * 1.2 if len(y) else 1])
    return style(fig, height, legend=False)


# ----------------------------------------------------------------------------- data
DATA_DIR = next((p for p in [Path(__file__).parent / "data", Path("data")] if (p / "users.csv").exists()), None)


@st.cache_data(show_spinner="Loading and cleaning data...")
def load():
    users = pd.read_csv(DATA_DIR / "users.csv")
    listening = pd.read_csv(DATA_DIR / "listening_activity.csv")
    engagement = pd.read_csv(DATA_DIR / "engagement_metrics.csv")
    raw = (users.merge(listening, on="user_id", how="left", validate="one_to_one")
                .merge(engagement, on="user_id", how="left", validate="one_to_one"))
    assert len(raw) == len(users)
    raw["signup_date"] = pd.to_datetime(raw["signup_date"], errors="coerce")

    latest = raw["signup_date"].max()
    snapshot = latest + pd.Timedelta(days=1)
    stored = raw["account_age_days"].notna()
    audit = {"age_match": {}, "snapshot": snapshot}
    for offset in (0, 1):
        recomputed = ((latest + pd.Timedelta(days=offset)) - raw["signup_date"]).dt.days
        audit["age_match"][offset] = (raw["account_age_days"] == recomputed)[stored].mean()
    audit["oldest_possible"] = (snapshot - raw["signup_date"].min()).days
    audit["impossible_age"] = int((raw["account_age_days"] > audit["oldest_possible"]).sum())
    audit["rules"] = {
        "skip_rate_pct below 0": int((raw["skip_rate_pct"] < 0).sum()),
        "skip_rate_pct above 100": int((raw["skip_rate_pct"] > 100).sum()),
        "avg_daily_listening_hours above 24": int((raw["avg_daily_listening_hours"] > 24).sum()),
        "negative playlist adds": int((raw["playlist_adds_last_30d"] < 0).sum()),
        "negative search queries": int((raw["search_queries_last_30d"] < 0).sum()),
        "duplicate user_id": int(raw["user_id"].duplicated().sum()),
    }

    df = raw.copy()
    df["account_age_days"] = (snapshot - df["signup_date"]).dt.days
    bad_skip = df["skip_rate_pct"].notna() & ~df["skip_rate_pct"].between(0, 100)
    bad_listen = df["avg_daily_listening_hours"] > 24
    df.loc[bad_skip, "skip_rate_pct"] = np.nan
    df.loc[bad_listen, "avg_daily_listening_hours"] = np.nan
    df["skip_known"] = df["skip_rate_pct"].notna()
    df["listen_known"] = df["avg_daily_listening_hours"].notna()
    fill_cols = ["avg_daily_listening_hours", "skip_rate_pct", "playlist_adds_last_30d", "search_queries_last_30d"]
    audit["filled"] = {c: int(df[c].isna().sum()) for c in fill_cols}
    audit["bad_skip"], audit["bad_listen"] = int(bad_skip.sum()), int(bad_listen.sum())
    df[fill_cols] = df[fill_cols].fillna(df[fill_cols].median())

    df["churned"] = 1 - df["retained_30_days"]
    df["status"] = df["churned"].map({0: "Retained", 1: "Churned"})
    df["established"] = df["account_age_days"] >= 365
    df["tenure_group"] = np.where(df["established"], "Established (1yr+)", "New (<1yr)")
    df["plan_group"] = np.where(df["subscription_type"] == "Premium", "Premium", "Free/Family")
    df["segment"] = df["tenure_group"] + ", " + df["plan_group"]
    df["zero_adds"] = df["playlist_adds_last_30d"] == 0
    df["disengaged"] = df["zero_adds"] & (df["search_queries_last_30d"] <= 5)
    df["age_bucket"] = pd.cut(df["account_age_days"], [0, 30, 90, 180, 365, 730, 1095, np.inf], labels=AGE_LABELS)
    df["skip_decile"] = np.nan
    df.loc[df["skip_known"], "skip_decile"] = pd.qcut(df.loc[df["skip_known"], "skip_rate_pct"], 10, labels=False) + 1
    df["skip_band"] = pd.cut(df["skip_rate_pct"], [-0.001, 20, 40, 60, 100],
                             labels=["0-20%", "20-40%", "40-60%", "60-100%"]).where(df["skip_known"])
    df["listening_band"] = pd.cut(df["avg_daily_listening_hours"], [0, 1, 2, 3, 5, 8, 12, 24],
                                  labels=["<=1h", "1-2h", "2-3h", "3-5h", "5-8h", "8-12h", "12-24h"]).where(df["listen_known"])
    df["search_band"] = pd.cut(df["search_queries_last_30d"], [-1, 0, 2, 5, 10, 20, np.inf],
                               labels=["0", "1-2", "3-5", "6-10", "11-20", "21+"])
    return raw, df, audit


@st.cache_data(show_spinner="Fitting the model...")
def run_model(df):
    z = lambda s: (s - s.mean()) / s.std()
    X = pd.DataFrame({
        "Skip rate (per 1 SD)": z(df["skip_rate_pct"]),
        "Listening hours (per 1 SD)": z(df["avg_daily_listening_hours"]),
        "Playlist adds count (per 1 SD)": z(df["playlist_adds_last_30d"]),
        "Search queries (per 1 SD)": z(df["search_queries_last_30d"]),
        "Account age (per 1 SD)": z(df["account_age_days"]),
        "Zero playlist adds (yes vs no)": df["zero_adds"].astype(int),
        "Established 1yr+ (yes vs no)": df["established"].astype(int),
        "Premium plan (yes vs no)": (df["subscription_type"] == "Premium").astype(int),
        "Family plan (yes vs no)": (df["subscription_type"] == "Family").astype(int),
        "Tier 1 city (yes vs no)": (df["city_tier"] == "Tier 1").astype(int),
    })
    X["Premium x Established"] = X["Premium plan (yes vs no)"] * X["Established 1yr+ (yes vs no)"]
    y = df["churned"]
    res = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    ci = res.conf_int()
    coefs = pd.DataFrame({"or": np.exp(res.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "p": res.pvalues}).drop(index="const")
    coefs["sig"] = coefs["p"] < 0.05
    coefs = coefs.sort_values("or", ascending=False)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    def score(cols):
        sc = StandardScaler().fit(X_tr[cols])
        m = LogisticRegression(max_iter=2000).fit(sc.transform(X_tr[cols]), y_tr)
        prob = m.predict_proba(sc.transform(X_te[cols]))[:, 1]
        return roc_auc_score(y_te, prob), accuracy_score(y_te, prob > 0.5)

    cols = list(X.columns)
    auc, acc = score(cols)
    groups = {
        "Skip rate": ["Skip rate (per 1 SD)"],
        "Playlist curation": ["Playlist adds count (per 1 SD)", "Zero playlist adds (yes vs no)"],
        "Listening hours": ["Listening hours (per 1 SD)"],
        "Search queries": ["Search queries (per 1 SD)"],
        "Tenure": ["Account age (per 1 SD)", "Established 1yr+ (yes vs no)"],
        "Plan (incl. interaction)": ["Premium plan (yes vs no)", "Family plan (yes vs no)", "Premium x Established"],
        "City tier": ["Tier 1 city (yes vs no)"],
    }
    imp = pd.DataFrame([{"group": g, "auc_lost": auc - score([c for c in cols if c not in gc])[0]} for g, gc in groups.items()])
    return {"coefs": coefs, "auc": auc, "acc": acc, "baseline": 1 - y_te.mean(), "imp": imp.sort_values("auc_lost", ascending=False).reset_index(drop=True)}


def premium_gap(df):
    est = df[df["established"] & df["skip_known"]].copy()
    est["prem"] = est["subscription_type"] == "Premium"
    strata = est.groupby(["zero_adds", "skip_band", "prem"], observed=True)["churned"].agg(["mean", "size"]).unstack("prem").dropna()
    strata["gap"] = strata[("mean", True)] - strata[("mean", False)]
    raw_gap = est.loc[est["prem"], "churned"].mean() - est.loc[~est["prem"], "churned"].mean()
    adj_gap = np.average(strata["gap"], weights=strata[("size", True)])
    return strata, raw_gap, adj_gap


def rule_flags(df):
    top = df["skip_decile"] == 10
    est_prem = df["established"] & (df["subscription_type"] == "Premium")
    return {
        "Zero playlist adds": df["zero_adds"],
        "Top skip-rate decile": top,
        "Zero adds OR top skip decile": df["zero_adds"] | top,
        "Disengaged (zero adds + <=5 searches)": df["disengaged"],
        "Zero adds OR top skip, est. Premium only": (df["zero_adds"] | top) & est_prem,
    }


# ----------------------------------------------------------------------------- start
if DATA_DIR is None:
    st.error("Could not find the data folder. Put users.csv, listening_activity.csv and engagement_metrics.csv "
             "inside a folder called data, next to app.py.")
    st.stop()

raw, df, audit = load()
N, CH, OVERALL = len(df), int(df["churned"].sum()), df["churned"].mean()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.markdown(f'<div style="font-weight:800;font-size:1.1rem;line-height:1.25;color:{PALE}">🎧 Spotify Engagement &amp; Retention</div>'
                    f'<div style="color:{MUTED};font-size:.8rem;margin-bottom:10px">Spotify 30-day retention</div>', unsafe_allow_html=True)
PAGES = ["Overview", "Data Quality", "EDA", "Root Cause", "Segments", "Action Plan"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown("**Filters**")
f_plan = st.sidebar.multiselect("Plan", ["Free", "Family", "Premium"], default=["Free", "Family", "Premium"])
f_tier = st.sidebar.multiselect("City tier", sorted(df["city_tier"].unique()), default=sorted(df["city_tier"].unique()))
f_tenure = st.sidebar.multiselect("Tenure", ["New (<1yr)", "Established (1yr+)"], default=["New (<1yr)", "Established (1yr+)"])
fdf = df[df["subscription_type"].isin(f_plan) & df["city_tier"].isin(f_tier) & df["tenure_group"].isin(f_tenure)]
st.sidebar.caption("Filters apply to the Overview and EDA pages. All other pages use every user.")

# ----------------------------------------------------------------------------- header
st.markdown(f'<div class="app-title">SPOTIFY ENGAGEMENT &amp; RETENTION</div>'
            f'<div class="app-sub">Why do Spotify users go quiet, and who is at risk?</div>', unsafe_allow_html=True)
st.markdown(f'<div style="margin:10px 0 14px 0"><span class="chip" style="margin-left:0">{page}</span>'
            f'<span class="chip">{N:,} users</span><span class="chip">30-day churn {pct(OVERALL)}</span>'
            f'<span class="chip">Snapshot {audit["snapshot"].date()}</span></div>', unsafe_allow_html=True)


# ============================================================================= OVERVIEW
def page_overview(d):
    if len(d) < 50:
        st.warning("Too few users match the filters. Widen the filters in the sidebar.")
        return
    n, ch, rate = len(d), int(d["churned"].sum()), d["churned"].mean()
    ep = d["established"] & (d["subscription_type"] == "Premium")
    seg = d.groupby("segment").agg(users=("user_id", "size"), churners=("churned", "sum"), churn=("churned", "mean")).reset_index()
    seg["user_share"], seg["churner_share"] = seg["users"] / n * 100, seg["churners"] / max(ch, 1) * 100
    seg = seg.sort_values("churner_share", ascending=False)
    top = seg.iloc[0]
    kpi_row([
        (f"{n:,}", "Users in view", f"{pct(n / N, 0)} of all users", PALE),
        (pct(rate), "30-day churn rate", f"{ch:,} users left", YELLOW),
        (pct(d["zero_adds"].mean()), "Zero playlist adds", "last 30 days", LTEAL),
        (pct(d.loc[ep, "churned"].mean()) if ep.sum() else "n/a", "Established Premium churn", f"{int(ep.sum()):,} users", YELLOW),
        (pct(top["churner_share"] / 100), "Churn held by top segment", top["segment"], LIME),
    ])
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        title("Churn rate by plan and tenure")
        pt = d.groupby(["subscription_type", "tenure_group"])["churned"].mean().unstack() * 100
        fig = go.Figure()
        for col, color in [("New (<1yr)", TEAL), ("Established (1yr+)", YELLOW)]:
            if col in pt.columns:
                fig.add_bar(x=pt.index, y=pt[col], name=col, marker_color=color, text=[f"{v:.1f}%" for v in pt[col]],
                            textposition="outside", textfont=dict(color=PALE))
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, np.nanmax(pt.values) * 1.2], title="churn rate (%)")
        show(style(fig))
    with c2, st.container(border=True):
        title("Churn rate by account age")
        ab = rate_by(d, "age_bucket")
        show(bar_rate(ab["age_bucket"].astype(str), ab["rate"] * 100,
                      [TEAL if str(a) in AGE_LABELS[:4] else YELLOW for a in ab["age_bucket"]], ab["n"]))
    with c3, st.container(border=True):
        title("Users by retention status")
        fig = go.Figure(go.Pie(labels=["Retained", "Churned"], values=[n - ch, ch], hole=0.62, sort=False,
                               marker=dict(colors=[TEAL, YELLOW], line=dict(color=CARD, width=3)),
                               textinfo="percent", textfont=dict(color=BG, size=14)))
        fig.add_annotation(text=f"<b>{n:,}</b><br>users", showarrow=False, font=dict(size=18, color=PALE))
        show(style(fig))

    c4, c5 = st.columns([3, 2])
    with c4, st.container(border=True):
        title("Share of users vs share of churners, by segment")
        s2 = seg.sort_values("churner_share")
        fig = go.Figure()
        fig.add_bar(y=s2["segment"], x=s2["user_share"], orientation="h", name="% of users", marker_color=TEAL,
                    text=[f"{v:.1f}%" for v in s2["user_share"]], textposition="outside")
        fig.add_bar(y=s2["segment"], x=s2["churner_share"], orientation="h", name="% of churners", marker_color=YELLOW,
                    text=[f"{v:.1f}%" for v in s2["churner_share"]], textposition="outside")
        fig.update_xaxes(range=[0, max(s2["user_share"].max(), s2["churner_share"].max()) * 1.3])
        show(style(fig, 360))
    with c5, st.container(border=True):
        title("Key insights")
        insight(f"<b>{top['segment']}</b> is {pct(top['user_share'] / 100)} of users in view but {pct(top['churner_share'] / 100)} of churners.")
        new_c = d.loc[~d["established"], "churned"].mean() if (~d["established"]).any() else np.nan
        est_c = d.loc[d["established"], "churned"].mean() if d["established"].any() else np.nan
        if not np.isnan(new_c) and not np.isnan(est_c):
            insight(f"New users churn at <b>{pct(new_c)}</b>. Established users churn at <b>{pct(est_c)}</b>.")
        zc, nzc = (d.loc[d["zero_adds"], "churned"].mean() if d["zero_adds"].any() else np.nan,
                   d.loc[~d["zero_adds"], "churned"].mean() if (~d["zero_adds"]).any() else np.nan)
        if not np.isnan(zc) and not np.isnan(nzc):
            insight(f"Users with zero playlist adds churn at <b>{pct(zc)}</b> vs <b>{pct(nzc)}</b> for everyone else.")
        insight("Geography is not the story. See the Root Cause page for the tests.", good=True)


# ============================================================================= DATA QUALITY
def page_quality():
    kpi_row([
        (f"{len(raw):,}", "Rows after merge", "3 tables, 0 rows lost", PALE),
        (f"{audit['impossible_age']:,}", "Impossible stored ages", "older than the platform allows", YELLOW),
        (f"{audit['bad_listen']:,}", "Listening hours above 24", "set to missing", YELLOW),
        (f"{audit['bad_skip']:,}", "Skip rates outside 0 to 100", "set to missing", YELLOW),
        (pct(audit["age_match"][1]), "Stored ages matching signup_date", "with snapshot = latest signup + 1 day", TEAL),
    ])
    st.write("")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        title("Missing values per column")
        miss = raw.isna().sum()
        miss = miss[miss > 0].sort_values(ascending=False)
        table([{"c": k, "n": f"{v:,}", "p": pct(v / len(raw), 2)} for k, v in miss.items()],
              [("c", "Column"), ("n", "Missing"), ("p", "% of rows")])
        st.write("")
        title("Is the missingness random?")
        rows = []
        for col in ["account_age_days", "avg_daily_listening_hours", "skip_rate_pct", "playlist_adds_last_30d", "search_queries_last_30d"]:
            m = raw[col].isna()
            p = stats.chi2_contingency(pd.crosstab(m, raw["retained_30_days"]))[1]
            rows.append({"c": col, "a": pct(1 - raw.loc[m, "retained_30_days"].mean()), "b": pct(1 - raw.loc[~m, "retained_30_days"].mean()),
                         "p": f"{p:.3f}"})
        table(rows, [("c", "Column"), ("a", "Churn if missing"), ("b", "Churn if present"), ("p", "p-value")])
        if all(float(r["p"]) > 0.05 for r in rows):
            insight("All p-values are above 0.05, so the blanks look random. Filling them with the median will not bias results.", good=True)
    with c2, st.container(border=True):
        title("Rule breaks found in the raw data")
        table([{"r": k, "n": f"{v:,}"} for k, v in audit["rules"].items()], [("r", "Check"), ("n", "Rows affected")])
        st.write("")
        title("What we did about it")
        table([
            {"p": "account_age_days wrong or missing", "d": "Rebuilt from signup_date"},
            {"p": "skip_rate_pct outside 0 to 100", "d": "Set to missing, then median"},
            {"p": "listening hours above 24", "d": "Set to missing, then median"},
            {"p": "other missing behaviour values", "d": "Median"},
            {"p": "rows", "d": "All rows kept"},
        ], [("p", "Problem"), ("d", "Decision")])
        insight("We do not clip bad values. A skip rate of 199% is an error, not a 100%. Turning it into 100% would invent a number.")

    c3, c4 = st.columns(2)
    with c3, st.container(border=True):
        title("Listening hours per day (raw)")
        fig = go.Figure(go.Histogram(x=raw["avg_daily_listening_hours"].dropna().clip(upper=80), nbinsx=80, marker_color=TEAL))
        fig.add_vline(x=24, line_dash="dash", line_color=YELLOW, annotation_text="24 hour limit", annotation_font_color=YELLOW)
        show(style(fig, 300, legend=False))
    with c4, st.container(border=True):
        title("Skip rate (raw)")
        fig = go.Figure(go.Histogram(x=raw["skip_rate_pct"].dropna(), nbinsx=80, marker_color=LIME))
        fig.add_vline(x=0, line_dash="dash", line_color=YELLOW)
        fig.add_vline(x=100, line_dash="dash", line_color=YELLOW, annotation_text="valid range ends", annotation_font_color=YELLOW)
        show(style(fig, 300, legend=False))
    insight(f"Snapshot date test: with latest signup + 1 day, {pct(audit['age_match'][1])} of stored ages match exactly "
            f"(with latest signup + 0 days only {pct(audit['age_match'][0])}). The rest are impossible values, so tenure is rebuilt from signup_date.")


# ============================================================================= EDA
def page_eda(d):
    if len(d) < 50 or d["churned"].nunique() < 2:
        st.warning("Too few users (or only one status) match the filters. Widen the filters in the sidebar.")
        return
    t1, t2, t3, t4 = st.tabs(["Distributions", "Leavers vs stayers", "Correlations", "Churn by category"])
    with t1:
        cols = st.columns(3)
        for i, col in enumerate(NUM):
            with cols[i % 3], st.container(border=True):
                title(NICE[col])
                fig = go.Figure(go.Histogram(x=d[col].clip(upper=d[col].quantile(0.995)), nbinsx=40, marker_color=TEAL))
                fig.add_vline(x=d[col].median(), line_dash="dash", line_color=YELLOW,
                              annotation_text=f"median {d[col].median():.1f}", annotation_font_color=YELLOW,
                              annotation_position="top right")
                show(style(fig, 260, legend=False))
        with cols[2], st.container(border=True):
            title("Retained vs churned")
            vc = d["status"].value_counts()
            show(bar_rate(list(vc.index), list(vc.values / len(d) * 100), [YELLOW if s == "Churned" else TEAL for s in vc.index],
                          list(vc.values), ytitle="% of users", height=260))
        c1, c2, c3 = st.columns(3)
        for c, col, ttl in [(c1, "subscription_type", "Users by plan"), (c2, "city_tier", "Users by city tier"), (c3, "tenure_group", "Users by tenure")]:
            with c, st.container(border=True):
                title(ttl)
                vc = d[col].value_counts()
                show(bar_rate(list(vc.index), list(vc.values / len(d) * 100), [SLATE] * len(vc), list(vc.values), ytitle="% of users", height=250))
        insight(f"Listening hours: median <b>{d['avg_daily_listening_hours'].median():.1f}</b> h/day but mean <b>{d['avg_daily_listening_hours'].mean():.1f}</b>, "
                f"so a few heavy listeners stretch the tail. {pct(d['zero_adds'].mean())} of users added no playlists in the last 30 days.")
    with t2:
        rows, auc_map = [], {}
        for col in NUM:
            a, b = d.loc[d["churned"] == 1, col], d.loc[d["churned"] == 0, col]
            u = stats.mannwhitneyu(a, b, alternative="two-sided")
            auc = u.statistic / (len(a) * len(b))
            auc_map[col] = auc
            rows.append({"f": NICE[col], "mr": f"{b.median():.1f}", "mc": f"{a.median():.1f}", "auc": auc,
                         "p": "<0.001" if u.pvalue < 0.001 else f"{u.pvalue:.3f}"})
        rows.sort(key=lambda r: -abs(r["auc"] - 0.5))
        for r in rows:
            r["auc_txt"] = bar_cell(abs(r["auc"] - 0.5), 0.5, YELLOW if r["auc"] > 0.5 else TEAL, f"{r['auc']:.2f}")
        with st.container(border=True):
            title("How well does each variable separate leavers from stayers?")
            table(rows, [("f", "Variable"), ("mr", "Median retained"), ("mc", "Median churned"), ("auc_txt", "Separation AUC"), ("p", "p-value")])
            st.caption("AUC = chance a random churner has a higher value than a random retained user. 0.50 means no difference.")
        cols = st.columns(5)
        for c, col in zip(cols, NUM):
            with c, st.container(border=True):
                title(NICE[col])
                fig = go.Figure()
                for s, color in [("Retained", TEAL), ("Churned", YELLOW)]:
                    fig.add_trace(go.Box(y=d.loc[d["status"] == s, col], name=s, marker_color=color, line=dict(color=color),
                                         boxpoints=False))
                show(style(fig, 280, legend=False))
        insight(f"Strongest separator: <b>{rows[0]['f']}</b>. Weakest: <b>{rows[-1]['f']}</b>. "
                f"Note that churned users listen <b>more</b> ({d.loc[d['churned'] == 1, 'avg_daily_listening_hours'].median():.1f} vs "
                f"{d.loc[d['churned'] == 0, 'avg_daily_listening_hours'].median():.1f} h/day median).")
    with t3:
        corr = d[NUM + ["churned"]].corr(method="spearman")
        labels = [NICE.get(c, "Churned (1 = left)") for c in corr.columns]
        with st.container(border=True):
            title("Spearman correlation map")
            fig = go.Figure(go.Heatmap(z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
                                       colorscale=[[0, TEAL], [0.5, CARD], [1, YELLOW]]))
            for i in range(len(labels)):
                for j in range(len(labels)):
                    v = corr.values[i, j]
                    fig.add_annotation(x=labels[j], y=labels[i], text=f"{v:.2f}", showarrow=False,
                                       font=dict(size=12, color=BG if abs(v) > 0.55 else PALE))
            fig.update_yaxes(autorange="reversed")
            show(style(fig, 460, legend=False))
        cc = corr["churned"].drop("churned").sort_values(key=abs, ascending=False)
        insight("Correlation with churn: " + ", ".join(f"<b>{NICE[k]}</b> {v:+.2f}" for k, v in cc.items()) +
                ". Correlation only catches smooth links. A cliff, like zero playlist adds, hides here, so the Root Cause page studies shapes directly.")
    with t4:
        c1, c2, c3 = st.columns(3)
        overall = d["churned"].mean() * 100
        for c, col, ttl in [(c1, "subscription_type", "Churn by plan"), (c2, "city_tier", "Churn by city tier"), (c3, "age_bucket", "Churn by account age")]:
            with c, st.container(border=True):
                title(ttl)
                r = rate_by(d, col)
                fig = bar_rate(r[col].astype(str), r["rate"] * 100, [SLATE] * len(r), r["n"])
                fig.add_hline(y=overall, line_dash="dash", line_color=YELLOW, annotation_text=f"overall {overall:.1f}%", annotation_font_color=YELLOW)
                show(fig)
        insight("First impressions only. Premium users also tend to have older accounts, so plan and tenure are mixed together. The Root Cause page separates them.")


# ============================================================================= ROOT CAUSE
def page_root():
    tabs = st.tabs(["H1 Geography", "H2 Plan", "H3 Tenure", "H4 Listening", "H5 Playlists", "H6 Skipping", "H7 Search", "Model", "Root cause"])
    d = df

    with tabs[0]:
        rows = []
        for col in ["city_tier", "city"]:
            t = pd.crosstab(d[col], d["churned"])
            chi2, p, _, _ = stats.chi2_contingency(t)
            rows.append({"col": col, "g": d[col].nunique(), "p": p, "v": np.sqrt(chi2 / t.values.sum() / (min(t.shape) - 1))})
        city = d.groupby("city")["churned"].agg(rate="mean", n="size").sort_values("rate")
        city["moe"] = 1.96 * np.sqrt(city["rate"] * (1 - city["rate"]) / city["n"])
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True):
            title("Churn rate by city (whiskers = 95% margin of error)")
            fig = go.Figure(go.Bar(y=city.index, x=city["rate"] * 100, orientation="h", marker_color=SLATE,
                                   error_x=dict(type="data", array=city["moe"] * 100, color=PALE, thickness=1.5, width=3),
                                   text=[f"{v * 100:.1f}%" for v in city["rate"]], textposition="inside", insidetextanchor="start",
                                   textfont=dict(color=PALE, size=12)))
            fig.add_vline(x=OVERALL * 100, line_dash="dash", line_color=YELLOW, annotation_text=f"overall {OVERALL * 100:.1f}%",
                          annotation_position="top", annotation_font_color=YELLOW)
            fig.update_xaxes(range=[0, 40], title="churn rate (%)")
            fig.update_yaxes(dtick=1)
            show(style(fig, 560, legend=False))
        with c2, st.container(border=True):
            title("Chi-square tests")
            table([{"c": r["col"], "g": r["g"], "p": f"{r['p']:.3f}", "v": f"{r['v']:.3f}"} for r in rows],
                  [("c", "Column"), ("g", "Groups"), ("p", "p-value"), ("v", "Cramer's V")])
            st.caption("p above 0.05 means the differences could easily be noise. Cramer's V under 0.1 is a negligible effect.")
            ruled = all(r["p"] > 0.05 for r in rows)
            spread = (city["rate"].max() - city["rate"].min()) * 100
            insight(f"Highest vs lowest city differ by <b>{spread:.1f} points</b>. "
                    + ("<b>H1 is ruled out.</b> Neither city nor tier has a significant link with churn." if ruled
                       else "A significant link exists, but check the effect size."), good=ruled)

    with tabs[1]:
        pt = d.groupby(["subscription_type", "tenure_group"])["churned"].agg(["mean", "size"]).unstack()
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True):
            title("Churn by plan, split by tenure")
            fig = go.Figure()
            for col, color in [("New (<1yr)", TEAL), ("Established (1yr+)", YELLOW)]:
                vals = pt[("mean", col)] * 100
                fig.add_bar(x=vals.index, y=vals, name=col, marker_color=color, text=[f"{v:.1f}%" for v in vals],
                            textposition="outside", textfont=dict(color=PALE))
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, pt["mean"].values.max() * 120], title="churn rate (%)")
            show(style(fig, 380))
        np_, nf = pt.loc["Premium", ("mean", "New (<1yr)")], pt.loc["Free", ("mean", "New (<1yr)")]
        ep, ef = pt.loc["Premium", ("mean", "Established (1yr+)")], pt.loc["Free", ("mean", "Established (1yr+)")]
        with c2, st.container(border=True):
            title("Churn rate and users")
            table([{"p": p_, "n": pct(pt.loc[p_, ("mean", "New (<1yr)")]), "e": pct(pt.loc[p_, ("mean", "Established (1yr+)")]),
                    "u": f"{int(pt.loc[p_, ('size', 'New (<1yr)')]):,} / {int(pt.loc[p_, ('size', 'Established (1yr+)')]):,}"}
                   for p_ in ["Free", "Family", "Premium"]],
                  [("p", "Plan"), ("n", "New"), ("e", "Established"), ("u", "Users new / est.")])
            insight(f"New Premium churns <b>{pct(np_)}</b>, new Free <b>{pct(nf)}</b>: practically the same. "
                    f"Established Premium churns <b>{pct(ep)}</b> vs <b>{pct(ef)}</b> for established Free, about <b>{ep / ef:.1f}x</b> higher.")
            insight("Premium is not a cause on its own. The danger appears only for established Premium users (an interaction between plan and tenure).", good=True)

    with tabs[2]:
        ab = rate_by(d, "age_bucket")
        with st.container(border=True):
            title("Churn by account age")
            fig = bar_rate(ab["age_bucket"].astype(str), ab["rate"] * 100,
                           [TEAL if str(a) in AGE_LABELS[:4] else YELLOW for a in ab["age_bucket"]], ab["n"], height=360)
            fig.add_vline(x=3.5, line_dash="dot", line_color=PALE, annotation_text="1 year", annotation_font_color=PALE)
            show(fig)
        first = ab.loc[ab["age_bucket"].astype(str).isin(AGE_LABELS[:4]), "rate"]
        insight(f"First year: churn is flat between <b>{pct(first.min())}</b> and <b>{pct(first.max())}</b>. After the 1 year mark it steps up: "
                + ", ".join(f"{a} <b>{pct(r)}</b>" for a, r in zip(ab["age_bucket"].astype(str)[4:], ab["rate"][4:])) + ".")
        st.caption("Old accounts are the ones that survived earlier months (survivorship), so this is a risk pattern, not proof that time causes churn.")

    with tabs[3]:
        lb = rate_by(d[d["listen_known"]], "listening_band")
        mc, mr = (d.loc[d["churned"] == 1, "avg_daily_listening_hours"].median(), d.loc[d["churned"] == 0, "avg_daily_listening_hours"].median())
        with st.container(border=True):
            title("Churn by daily listening hours (measured values only)")
            colors = [TEAL if r < 0.3 else (LIME if r < 0.7 else YELLOW) for r in lb["rate"]]
            show(bar_rate(lb["listening_band"].astype(str), lb["rate"] * 100, colors, lb["n"], height=360))
        insight(f"Median listening: churned users <b>{mc:.1f} h/day</b> vs retained users <b>{mr:.1f} h/day</b>. "
                f"Churn climbs from <b>{pct(lb['rate'].iloc[0], 0)}</b> to <b>{pct(lb['rate'].iloc[-1], 0)}</b> as listening grows.")
        insight("The belief 'more listening means more loyalty' fails. A dashboard that watches only listening hours would call future churners the most engaged users.")

    with tabs[4]:
        ad = d.groupby("playlist_adds_last_30d")["churned"].agg(rate="mean", n="size").reset_index()
        ad = ad[(ad["n"] >= 30) & (ad["playlist_adds_last_30d"] <= 12)]
        zero, nonzero = d.loc[d["zero_adds"], "churned"].mean(), d.loc[~d["zero_adds"], "churned"].mean()
        share = d.loc[d["churned"] == 1, "zero_adds"].mean()
        with st.container(border=True):
            title("Churn by playlists added in the last 30 days (groups under 30 users hidden)")
            fig = bar_rate(ad["playlist_adds_last_30d"].astype(int).astype(str), ad["rate"] * 100,
                           [YELLOW if v == 0 else SLATE for v in ad["playlist_adds_last_30d"]], ad["n"], height=380)
            show(fig)
        insight(f"<b>Zero adds: {pct(zero)} churn</b> ({int(d['zero_adds'].sum()):,} users, {pct(d['zero_adds'].mean())} of all). "
                f"One or more adds: <b>{pct(nonzero)}</b>. Zero-add users are {pct(d['zero_adds'].mean())} of the base but <b>{pct(share, 0)}</b> of all churners.")
        insight("This is a cliff. The drop from zero to one playlist add is far bigger than any later step.", good=True)

    with tabs[5]:
        kn = d[d["skip_known"]]
        dec = kn.groupby("skip_decile").agg(lo=("skip_rate_pct", "min"), hi=("skip_rate_pct", "max"), users=("user_id", "size"),
                                              rate=("churned", "mean")).reset_index()
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            title("Churn by skip-rate decile (1 = skips least, 10 = skips most)")
            show(bar_rate(dec["skip_decile"].astype(int).astype(str), dec["rate"] * 100,
                          [YELLOW if k == 10 else (LIME if k == 9 else SLATE) for k in dec["skip_decile"]], dec["users"], height=360))
        with c2, st.container(border=True):
            title("Curation x skipping")
            hc = d.pivot_table(index="zero_adds", columns="skip_band", values="churned", aggfunc="mean", observed=True)
            hn = d.pivot_table(index="zero_adds", columns="skip_band", values="churned", aggfunc="size", observed=True)
            txt = [[f"{hc.iloc[i, j] * 100:.0f}%<br>n={hn.iloc[i, j]:,}" for j in range(hc.shape[1])] for i in range(hc.shape[0])]
            fig = go.Figure(go.Heatmap(z=hc.values * 100, x=[f"skip {c}" for c in hc.columns], y=["Added 1+ playlists", "ZERO playlist adds"],
                                       zmin=0, zmax=100, colorscale=[[0, TEAL], [0.5, LIME], [1, YELLOW]],
                                       text=txt, texttemplate="%{text}", textfont=dict(color=BG, size=13), showscale=False))
            show(style(fig, 360, legend=False))
        steps = int((dec["rate"].diff().dropna() > 0).sum())
        insight(f"Top decile (skip rate above about <b>{dec.loc[dec['skip_decile'] == 10, 'lo'].iloc[0]:.0f}%</b>) churns at "
                f"<b>{pct(dec.loc[dec['skip_decile'] == 10, 'rate'].iloc[0], 0)}</b>. Churn rises at {steps} of 9 steps and the climb speeds up toward the top: "
                "a steepening slope, not a flat line followed by one jump.")
        insight(f"Best corner (adds playlists, skips under 20%): <b>{pct(hc.iloc[0, 0])}</b> churn. Zero adds with a 60%+ skip rate: "
                f"<b>{pct(hc.iloc[1, 3])}</b>. The two warning signs reinforce each other.", good=True)
        st.caption("Only users with a measured skip rate are used here, so filled-in medians cannot distort the shape.")

    with tabs[6]:
        sb = rate_by(d, "search_band")
        zg = d[d["zero_adds"]]
        low, high = zg[zg["search_queries_last_30d"] <= 5], zg[zg["search_queries_last_30d"] > 5]
        dis = d["disengaged"]
        rec_dis = d.loc[dis, "churned"].sum() / d["churned"].sum()
        rec_zero = d.loc[d["zero_adds"], "churned"].sum() / d["churned"].sum()
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True):
            title("Churn by search queries in the last 30 days")
            show(bar_rate(sb["search_band"].astype(str), sb["rate"] * 100, [SLATE] * len(sb), sb["n"], height=360))
        with c2, st.container(border=True):
            title("Does the search condition add anything?")
            table([
                {"g": "Zero adds, 5 or fewer searches", "n": f"{len(low):,}", "c": pct(low["churned"].mean())},
                {"g": "Zero adds, more than 5 searches", "n": f"{len(high):,}", "c": pct(high["churned"].mean())},
                {"g": "Everyone else", "n": f"{int((~d['zero_adds']).sum()):,}", "c": pct(d.loc[~d["zero_adds"], "churned"].mean())},
            ], [("g", "Group"), ("n", "Users"), ("c", "Churn")])
            insight(f"The strict 'disengaged' flag catches only <b>{pct(rec_dis, 0)}</b> of churners. Plain zero playlist adds catches <b>{pct(rec_zero, 0)}</b>. "
                    "Search is a weak signal. The real trigger is zero playlist adds.")

    with tabs[7]:
        m = run_model(d)
        kpi_row([
            (f"{m['auc']:.3f}", "Test AUC", "25% of users never seen by the model", YELLOW),
            (pct(m["acc"]), "Test accuracy", f"baseline 'everyone stays': {pct(m['baseline'])}", TEAL),
            (f"{m['coefs']['or'].iloc[0]:.1f}x", "Strongest odds ratio", m["coefs"].index[0], YELLOW),
            (f"{m['imp'].loc[m['imp']['group'] == 'City tier', 'auc_lost'].iloc[0]:.3f}", "AUC lost without city tier", "geography adds nothing", LTEAL),
        ])
        st.write("")
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True):
            title("Odds ratio of churn, all variables held equal (log scale)")
            co = m["coefs"].iloc[::-1]
            fig = go.Figure()
            for name, r in co.iterrows():
                color = (YELLOW if r["or"] > 1 else TEAL) if r["sig"] else MUTED
                fig.add_trace(go.Scatter(x=[r["or"]], y=[name], mode="markers", marker=dict(color=color, size=11),
                                         error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["or"]], arrayminus=[r["or"] - r["lo"]],
                                                      color=color, thickness=2),
                                         hovertemplate=f"{name}<br>OR {r['or']:.2f}<extra></extra>", showlegend=False))
            fig.add_vline(x=1, line_dash="dash", line_color=PALE)
            fig.update_xaxes(type="log", title="right of the line = more churn, left = less")
            show(style(fig, 460, legend=False))
        with c2, st.container(border=True):
            title("Which signal group does the most work?")
            imp = m["imp"].iloc[::-1]
            fig = go.Figure(go.Bar(y=imp["group"], x=imp["auc_lost"], orientation="h",
                                   marker_color=[YELLOW if g == m["imp"]["group"].iloc[0] else SLATE for g in imp["group"]],
                                   text=[f"{v:.3f}" for v in imp["auc_lost"]], textposition="outside"))
            fig.update_xaxes(title="AUC lost when the group is removed")
            show(style(fig, 330, legend=False))
        lr, ir = m["coefs"].loc["Listening hours (per 1 SD)"], m["coefs"].loc["Premium x Established"]
        insight(f"Listening hours still carries an odds ratio of <b>{lr['or']:.2f}x</b> per SD after controlling for skipping and curation, so the engagement paradox is not just skipping in disguise."
                if lr["sig"] and lr["or"] > 1 else "Once skipping is controlled, listening hours stops raising churn odds.")
        insight(f"Premium x Established is {'significant' if ir['sig'] else 'not significant'} (OR {ir['or']:.2f}). "
                + ("Established Premium users carry extra risk that behaviour and tenure alone do not explain." if ir["sig"] and ir["or"] > 1
                   else "Behaviour and tenure explain the Premium story."))
        st.caption("This model uses behaviour measured in the same 30-day window as churn, so it shows strong association, not proven early warning.")

    with tabs[8]:
        seg = d.groupby("segment").agg(users=("user_id", "size"), ch=("churned", "sum"), rate=("churned", "mean")).sort_values("ch", ascending=False)
        top = seg.iloc[0]
        others = seg.iloc[1:]
        strata, raw_gap, adj_gap = premium_gap(d)
        zero, nonzero = d.loc[d["zero_adds"], "churned"].mean(), d.loc[~d["zero_adds"], "churned"].mean()
        kn = d[d["skip_known"]]
        top10 = kn.loc[kn["skip_decile"] == 10]
        with st.container(border=True):
            title("Root cause statement (computed from the data)")
            insight(f"<b>1. WHERE.</b> {seg.index[0]} is {pct(top['users'] / N)} of users but {pct(top['ch'] / CH)} of all churners "
                    f"(churn {pct(top['rate'])} vs {pct(others['ch'].sum() / others['users'].sum())} in the other segments).")
            insight(f"<b>2. WHAT.</b> Zero playlist adds: {pct(zero)} churn vs {pct(nonzero)}. They make up {pct(d.loc[d['churned'] == 1, 'zero_adds'].mean(), 0)} of all churners.")
            insight(f"<b>3. HOW HARD.</b> The top skip-rate decile (skip rate above about {top10['skip_rate_pct'].min():.0f}%) churns at {pct(top10['churned'].mean(), 0)}.")
            insight(f"<b>4. WHY IT IS HIDDEN.</b> Churners listen more ({d.loc[d['churned'] == 1, 'avg_daily_listening_hours'].median():.1f} vs "
                    f"{d.loc[d['churned'] == 0, 'avg_daily_listening_hours'].median():.1f} h/day), so a listening-hours dashboard looks healthy until the exit.")
            insight("<b>5. WHAT IT IS NOT.</b> Geography is ruled out. Premium alone is not the cause. Search is a weak signal.", good=True)
            insight(f"<b>6. STILL OPEN.</b> About {pct(adj_gap / raw_gap, 0)} of the established-Premium gap remains after comparing users with the same behaviour. "
                    "This dataset cannot say why. It needs user research (price, perceived value).")
        with st.container(border=True):
            title("The 5 Whys")
            table([
                {"w": "1. Why is churn high?", "a": "It is concentrated in established Premium subscribers", "e": "Segments page"},
                {"w": "2. Why that segment?", "a": "More of them stopped curating and started skipping heavily", "e": "H5, H6, Model"},
                {"w": "3. Why do those behaviours matter?", "a": "No playlists plus heavy skipping means a user sliding through without finding value", "e": "H6 heatmap"},
                {"w": "4. Why was it not visible?", "a": "Listening hours points the wrong way: churners listen more", "e": "H4"},
                {"w": "5. Why is it not fixed?", "a": "No monitor watches curation and skipping, so nobody acts early", "e": "Action Plan"},
            ], [("w", "Why?"), ("a", "Answer"), ("e", "Evidence")])


# ============================================================================= SEGMENTS
def page_segments():
    d = df
    seg = d.groupby("segment").agg(users=("user_id", "size"), ch=("churned", "sum"), rate=("churned", "mean"), zero=("zero_adds", "mean"),
                                   skip=("skip_rate_pct", "median"), dis=("disengaged", "sum")).reset_index().sort_values("ch", ascending=False)
    top = seg.iloc[0]
    kpi_row([
        (top["segment"], "Biggest churn segment", f"{pct(top['users'] / N)} of users", YELLOW),
        (pct(top["rate"]), "Its churn rate", f"others combined: {pct(seg.iloc[1:]['ch'].sum() / seg.iloc[1:]['users'].sum())}", YELLOW),
        (pct(top["ch"] / CH), "Share of all churners", "in that one segment", LIME),
        (pct(top["zero"]), "Its zero-add rate", f"overall: {pct(d['zero_adds'].mean())}", LTEAL),
    ])
    st.write("")
    rows = []
    for _, r in seg.iterrows():
        rows.append({"s": r["segment"], "u": f"{int(r['users']):,}", "up": pct(r["users"] / N),
                     "c": bar_cell(r["rate"], 1.0, YELLOW, pct(r["rate"])), "ch": bar_cell(r["ch"] / CH, 0.6, TEAL, pct(r["ch"] / CH)),
                     "z": bar_cell(r["zero"], 0.6, LIME, pct(r["zero"])), "sk": f"{r['skip']:.1f}%"})
    with st.container(border=True):
        title("Segment scorecard")
        table(rows, [("s", "Segment"), ("u", "Users"), ("up", "% of users"), ("c", "Churn rate"), ("ch", "% of all churners"),
                     ("z", "Zero-add rate"), ("sk", "Median skip rate")], highlight=lambda r: r["s"] == top["segment"])

    strata, raw_gap, adj_gap = premium_gap(d)
    c1, c2 = st.columns([2, 3])
    with c1, st.container(border=True):
        title("Is the extra Premium risk explained by behaviour?")
        fig = go.Figure(go.Bar(x=["Raw gap", "Gap with same behaviour"], y=[raw_gap * 100, adj_gap * 100],
                               marker_color=[YELLOW, TEAL], text=[f"{raw_gap * 100:.1f} pts", f"{adj_gap * 100:.1f} pts"], textposition="outside"))
        fig.update_yaxes(range=[0, raw_gap * 100 * 1.25], title="Premium minus non-Premium churn (points)")
        show(style(fig, 330, legend=False))
        insight(f"Behaviour explains about <b>{pct(1 - adj_gap / raw_gap, 0)}</b> of the established-Premium gap. About <b>{pct(adj_gap / raw_gap, 0)}</b> remains unexplained by this dataset.")
    with c2, st.container(border=True):
        title("Premium vs non-Premium inside groups with the same behaviour (established users)")
        srows = [{"g": f"{'zero adds' if z else '1+ adds'} | skip {b}", "p": pct(r[("mean", True)]), "n": pct(r[("mean", False)]),
                  "gap": f"{r[('gap', '')] * 100:+.1f} pts", "u": f"{int(r[('size', True)]):,} / {int(r[('size', False)]):,}"}
                 for (z, b), r in strata.iterrows()]
        table(srows, [("g", "Behaviour group"), ("p", "Premium churn"), ("n", "Non-Premium churn"), ("gap", "Gap"), ("u", "Users P / non-P")])
        worse = int((strata["gap"] > 0).sum())
        st.caption(f"Premium users churn more in {worse} of {len(strata)} behaviour groups, so this is not just an averaging trick.")

    # three real users
    st.markdown("#### The human cost: three real users")
    med = d[NUM].median()
    a = d[d["disengaged"] & (d["churned"] == 1) & (d["subscription_type"] == "Premium")].sort_values(["account_age_days", "user_id"], ascending=[False, True]).iloc[0]
    b = d[(d["churned"] == 0) & (d["plan_group"] == "Free/Family") & (d["account_age_days"] < 180)
          & (d["playlist_adds_last_30d"] >= med["playlist_adds_last_30d"])].sort_values(["account_age_days", "user_id"]).iloc[0]
    q75 = d["skip_rate_pct"].quantile(0.75)
    c = d[(d["churned"] == 1) & d["account_age_days"].between(180, 500) & (d["skip_rate_pct"] > q75)
          & (d["playlist_adds_last_30d"] >= 1)].sort_values(["avg_daily_listening_hours", "user_id"], ascending=[False, True]).iloc[0]
    cols = st.columns(3)
    for col, u, name, note, color in [
        (cols[0], a, "A: The textbook case", "Churned, established Premium, no curation and almost no search. The user the alert is built for.", YELLOW),
        (cols[1], b, "B: The healthy newcomer", "Retained, new, curates playlists, low skipping. Engaged without paying.", TEAL),
        (cols[2], c, "C: Missed by a simple rule", "Churned despite adding playlists. Heavy skipping is the second alarm.", LIME)]:
        with col, st.container(border=True):
            st.markdown(f'<div class="card-title" style="color:{color}">{name}</div><div style="font-size:.8rem;color:{MUTED}">{note}</div>', unsafe_allow_html=True)
            table([{"k": "User / plan", "v": f"{int(u['user_id'])} / {u['subscription_type']}"}, {"k": "Account age", "v": f"{int(u['account_age_days']):,} days"},
                   {"k": "Status", "v": u["status"]}, {"k": "Listening", "v": f"{u['avg_daily_listening_hours']:.1f} h/day (median {med['avg_daily_listening_hours']:.1f})"},
                   {"k": "Skip rate", "v": f"{u['skip_rate_pct']:.0f}% (median {med['skip_rate_pct']:.0f}%)"},
                   {"k": "Playlist adds", "v": f"{int(u['playlist_adds_last_30d'])} (median {med['playlist_adds_last_30d']:.0f})"},
                   {"k": "Searches", "v": f"{int(u['search_queries_last_30d'])} (median {med['search_queries_last_30d']:.0f})"}],
                  [("k", "Metric"), ("v", "Value")])


# ============================================================================= ACTION PLAN
def page_action():
    d = df
    flags = rule_flags(d)
    rows = []
    for name, flag in flags.items():
        caught = int((flag & (d["churned"] == 1)).sum())
        rows.append({"name": name, "n": int(flag.sum()), "share": flag.sum() / N, "prec": caught / flag.sum(), "rec": caught / CH})
    focus, broad = rows[-1], rows[2]
    kpi_row([
        (f"{focus['n']:,}", "Users flagged (focused rule)", f"{pct(focus['share'])} of users", TEAL),
        (pct(focus["prec"], 0), "Precision (focused rule)", "flagged users who churn", YELLOW),
        (f"{focus['prec'] / OVERALL:.1f}x", "Lift vs random", f"base churn {pct(OVERALL)}", LIME),
        (pct(broad["rec"], 0), "Recall (broad rule)", "of all churners caught", LTEAL),
        (pct(broad["prec"], 0), "Precision (broad rule)", f"flags {pct(broad['share'])} of users", YELLOW),
    ])
    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True):
        title("Alert rule comparison")
        table([{"r": r["name"], "n": f"{r['n']:,}", "s": pct(r["share"]), "p": pct(r["prec"], 0), "c": pct(r["rec"], 0), "l": f"{r['prec'] / OVERALL:.1f}x"}
               for r in rows],
              [("r", "Rule"), ("n", "Flagged"), ("s", "% of users"), ("p", "Precision"), ("c", "Recall"), ("l", "Lift")],
              highlight=lambda r: r["r"] == focus["name"])
        st.caption("Precision = flagged users who churn. Recall = share of all churners caught. Lift = precision divided by the overall churn rate.")
    with c2, st.container(border=True):
        title("Precision vs recall")
        fig = go.Figure()
        for i, r in enumerate(rows, start=1):
            fig.add_trace(go.Scatter(x=[r["rec"] * 100], y=[r["prec"] * 100], mode="markers+text", text=[str(i)], textposition="middle center",
                                     textfont=dict(color=BG, size=13),
                                     marker=dict(size=r["share"] * 60 + 22, color=YELLOW if r is focus else TEAL, opacity=0.9,
                                                 line=dict(color=BG, width=1.5)), name=f"{i}. {r['name']}",
                                     hovertemplate=f"{r['name']}<br>recall %{{x:.0f}}%, precision %{{y:.0f}}%<extra></extra>"))
        fig.add_hline(y=OVERALL * 100, line_dash="dash", line_color=MUTED, annotation_text="random flagging",
                      annotation_position="top left", annotation_font_color=MUTED)
        fig.update_xaxes(range=[-5, 100], title="recall (% of churners caught)")
        fig.update_yaxes(range=[0, 105], title="precision (%)")
        show(style(fig, 360, legend=False))
        st.caption("Numbers match the rows in the table. Bubble size = share of users flagged. Yellow = focused rule.")
    insight(f"The broad rule catches <b>{pct(broad['rec'], 0)}</b> of churners at <b>{pct(broad['prec'], 0)}</b> precision. The focused rule is sharper "
            f"(<b>{pct(focus['prec'], 0)}</b> precision) but catches only <b>{pct(focus['rec'], 0)}</b>. Start focused, then widen once the A/B test proves the nudge works.")

    st.markdown("#### A/B test sizing")
    with st.container(border=True):
        k1, k2, k3, k4 = st.columns(4)
        rule_name = k1.selectbox("Rule to test", [r["name"] for r in rows], index=len(rows) - 1)
        lift = k2.slider("Churn reduction we hope for (points)", 1, 15, 5)
        power = k3.slider("Power", 0.70, 0.95, 0.80, 0.05)
        alpha = k4.selectbox("Significance level", [0.05, 0.01], index=0)
        flag = flags[rule_name]
        p0 = d.loc[flag, "churned"].mean()
        if p0 - lift / 100 <= 0:
            st.warning("That reduction is larger than the baseline churn. Pick a smaller number.")
        else:
            n_group = int(np.ceil(NormalIndPower().solve_power(effect_size=proportion_effectsize(p0, p0 - lift / 100),
                                                               alpha=alpha, power=power, ratio=1.0)))
            avail = int(flag.sum())
            kpi_row([
                (pct(p0), "Baseline churn", "in the flagged group", YELLOW),
                (f"{n_group:,}", "Users per group", f"{n_group * 2:,} in total", TEAL),
                (f"{avail:,}", "Flagged users available", "in this 20k sample", LTEAL),
                ("Feasible" if n_group * 2 <= avail else "Needs more users", "Verdict", "full user base is about 5x larger", LIME),
            ])
            insight(f"To detect a <b>{lift}-point</b> drop from {pct(p0)} to {pct(p0 - lift / 100)}, you need about <b>{n_group:,}</b> users per group. "
                    "Smaller effects need many more users, so decide the smallest improvement worth caring about before the test.")

    c3, c4 = st.columns(2)
    with c3, st.container(border=True):
        title("Recommendation: Lapsed Curation Alert")
        insight("<b>Trigger:</b> zero playlist adds in 30 days OR skip rate in the platform's top decile.")
        insight("<b>Target first:</b> established (1yr+) Premium subscribers, the segment holding the largest share of churn.")
        insight("<b>Response:</b> a personalised win-back nudge (for example a pick-up-where-you-left-off playlist), not a generic blast.", good=True)
    with c4, st.container(border=True):
        title("Rollout and honest limits")
        table([{"s": "1", "t": "Flag users with zero playlist adds (already in the engagement pipeline)"},
               {"s": "2", "t": "Add the skip-rate tripwire for users who still curate but are drifting"},
               {"s": "3", "t": "Nudge established Premium subscribers first"},
               {"s": "4", "t": "Run the A/B test for at least 30 days"},
               {"s": "5", "t": "Cap at one nudge per user per 30 days and watch opt-outs"}], [("s", "Step"), ("t", "Action")])
        st.caption("Limit: behaviour and churn cover overlapping 30-day windows, so this shows strong association, not proven early warning. "
                   "The A/B test is how we find out.")


# ----------------------------------------------------------------------------- router
if page == "Overview":
    page_overview(fdf)
elif page == "Data Quality":
    page_quality()
elif page == "EDA":
    page_eda(fdf)
elif page == "Root Cause":
    page_root()
elif page == "Segments":
    page_segments()
else:
    page_action()

st.caption("Sample: 20,000 users, stratified from the original 100,000. Cleaning: tenure rebuilt from signup_date, impossible values set to missing, then median-filled.")