"""
Tech-stock analysis: does headline sentiment relate to returns by day, week and month,
and does the relationship hold on data from 2016 onward?

Run AFTER tech_analysis.sql has built the tables:
    pip install pandas scipy matplotlib sqlalchemy psycopg2-binary
    python tech_analysis.py

Uses:    tech_panel (one row per ticker per day / week / month with news)
Outputs: results/tech_*.csv and charts/tech_*.png

How to read the output
    same = sentiment and return in the SAME day/week/month (do they move together?)
    next = sentiment today, return the NEXT trading day    (does it predict?) - daily only
    r    = Spearman rank correlation, as in prelim_analysis1.py
    CI/p = allow for tech stocks moving together on the same date. Treating every row
           as independent, as a plain correlation test does, makes p-values too small.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import create_engine

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/csci5707")
DISC, HOLD = "pre-2016", "post-2016"
PERIOD_LABEL = {DISC: "Discovery (pre-2016)", HOLD: "Holdout (2016+)"}
FREQS = ["daily", "weekly", "monthly"]
UNIT = {"daily": "day", "weekly": "week", "monthly": "month"}
HORIZONS = {"same": ("ret", "xret"), "next": ("next_ret", "next_xret")}  # raw, minus XLK
PAIRS = [("daily", "same"), ("daily", "next"), ("weekly", "same"), ("monthly", "same")]
MIN_NEWS_DAYS = 30      # "same companies" check: news days needed in BOTH periods
COVID_START = pd.Timestamp("2020-02-01")

os.makedirs("charts", exist_ok=True)
os.makedirs("results", exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
COLORS = {DISC: BLUE, HOLD: ORANGE}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "legend.frameon": False,
})


# ---------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------
def spearman_by_date(d, x, y):
    """Spearman r with a standard error clustered by date (period_start)."""
    d = d[["period_start", x, y]].dropna()
    n, dates = len(d), d["period_start"].nunique()
    if n < 30 or dates < 10:
        return dict(r=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan, n=n, dates=dates)
    zx, zy = (stats.zscore(stats.rankdata(d[c])) for c in (x, y))
    r = float(np.mean(zx * zy))                       # Pearson on ranks = Spearman
    score = pd.Series(zx * (zy - r * zx)).groupby(d["period_start"].to_numpy()).sum()
    se = float(np.sqrt((score ** 2).sum() * dates / (dates - 1)) / n)
    half = stats.t.ppf(0.975, dates - 1) * se
    return dict(r=r, se=se, ci_low=r - half, ci_high=r + half,
                p=float(2 * stats.t.sf(abs(r / se), dates - 1)), n=n, dates=dates)


def verdict(a, b):
    """Did the discovery result (a) show up again in the holdout (b)?"""
    if a["p"] >= 0.05:
        return "nothing to confirm" if b["p"] >= 0.05 else "new in holdout only"
    if b["p"] < 0.05 and np.sign(a["r"]) == np.sign(b["r"]):
        return "held"
    return "did not hold"


def save(fig, name):
    path = os.path.join("charts", name)
    fig.savefig(path)
    plt.close(fig)
    print("  saved", path)


def show(table):
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# ---------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------
panel = pd.read_sql("SELECT * FROM tech_panel", create_engine(DB_URL), parse_dates=["period_start"])
for f in FREQS:
    for p in (DISC, HOLD):
        d = panel[(panel.freq == f) & (panel.period == p)]
        print(f"{f:8s}{p:10s}{len(d):7,} rows  {d.ticker.nunique():3d} tickers")

# ---------------------------------------------------------------
# 2. Main result: correlation by frequency, horizon and period
# ---------------------------------------------------------------
main, hold = [], []
for f, h in PAIRS:
    res = {p: spearman_by_date(panel[(panel.freq == f) & (panel.period == p)], "sentiment", HORIZONS[h][0])
           for p in (DISC, HOLD)}
    main += [{"freq": f, "horizon": h, "period": p, **res[p]} for p in res]
    a, b = res[DISC], res[HOLD]
    z = (b["r"] - a["r"]) / np.hypot(a["se"], b["se"])
    hold.append({"freq": f, "horizon": h, "r_discovery": a["r"], "p_discovery": a["p"],
                 "r_holdout": b["r"], "p_holdout": b["p"], "change": b["r"] - a["r"],
                 "p_change": 2 * stats.norm.sf(abs(z)), "verdict": verdict(a, b)})
main, hold = pd.DataFrame(main), pd.DataFrame(hold)
main.to_csv("results/tech_correlations.csv", index=False)
hold.to_csv("results/tech_holdout.csv", index=False)
print("\nCorrelation of sentiment with returns (tech stocks):")
show(main.drop(columns="se"))
print("\nDoes it hold on 2016+ data?")
show(hold)

# ---------------------------------------------------------------
# 3. Average return by sentiment quintile (quintiles set within each period)
# ---------------------------------------------------------------
parts = []
for (f, p), d in panel.groupby(["freq", "period"]):
    d = d.assign(quintile=pd.qcut(d["sentiment"].rank(method="first"), 5, labels=range(1, 6)).astype(int))
    g = d.groupby("quintile").agg(n=("ret", "size"), avg_sentiment=("sentiment", "mean"),
                                  same_ret_pct=("ret", "mean"), next_day_ret_pct=("next_ret", "mean"),
                                  same_vs_xlk_pct=("xret", "mean"), next_day_vs_xlk_pct=("next_xret", "mean"))
    g.loc[:, g.columns.str.endswith("pct")] *= 100
    parts.append(g.reset_index().assign(freq=f, period=p))
quint = pd.concat(parts)
quint = quint[["freq", "period"] + [c for c in quint if c not in ("freq", "period")]]
quint["freq"] = pd.Categorical(quint["freq"], FREQS)
quint = quint.sort_values(["freq", "period", "quintile"], ascending=[True, False, True])
quint.to_csv("results/tech_quintiles.csv", index=False)
print("\nAverage return (%) by sentiment quintile (1 = most negative; next-day columns are daily only):")
show(quint)

# ---------------------------------------------------------------
# 4. Robustness: is the main result caused by something else?
# ---------------------------------------------------------------
news_days = panel[panel.freq == "daily"].groupby(["ticker", "period"]).size().unstack(fill_value=0)
same_cos = news_days[(news_days[DISC] >= MIN_NEWS_DAYS) & (news_days[HOLD] >= MIN_NEWS_DAYS)].index
checks = {
    "main result":                        (panel, "sentiment", 0),
    "return minus XLK (tech ETF)":        (panel, "sentiment", 1),
    "no price-recap headlines":           (panel, "sentiment_news", 0),
    "no price-recap, minus XLK":          (panel, "sentiment_news", 1),
    f"same {len(same_cos)} companies in both periods": (panel[panel.ticker.isin(same_cos)], "sentiment", 0),
    "holdout ends Jan 2020 (pre-COVID)":  (panel[panel.period_start < COVID_START], "sentiment", 0),
}
rob = []
for name, (data, x, which) in checks.items():
    for f, h in PAIRS:
        for p in (DISC, HOLD):
            s = spearman_by_date(data[(data.freq == f) & (data.period == p)], x, HORIZONS[h][which])
            rob.append({"check": name, "freq": f, "horizon": h, "period": p, **s})
rob = pd.DataFrame(rob)
rob.to_csv("results/tech_robustness.csv", index=False)
print("\nRobustness (Spearman r, * = p < 0.05):")
rob["cell"] = rob["r"].map("{:+.3f}".format) + np.where(rob["p"] < 0.05, "*", " ")
wide = rob.pivot(index="check", columns=["freq", "horizon", "period"], values="cell")
print(wide.reindex(index=list(checks), columns=pd.MultiIndex.from_tuples(
    [(f, h, p) for f, h in PAIRS for p in (DISC, HOLD)])).to_string())

# By year and by subsector
for key, fname in [("year", "tech_by_year.csv"), ("subsector", "tech_by_subsector.csv")]:
    d = panel.assign(year=panel.period_start.dt.year)
    groups = ["freq", key] if key == "year" else ["freq", "period", key]
    rows = [{**dict(zip(groups, k)), "horizon": h, **spearman_by_date(g, "sentiment", raw)}
            for k, g in d.groupby(groups) for h, (raw, _) in HORIZONS.items() if (k[0], h) in PAIRS]
    pd.DataFrame(rows).to_csv(f"results/{fname}", index=False)
by_year = pd.read_csv("results/tech_by_year.csv")

# ---------------------------------------------------------------
# 5. Charts
# ---------------------------------------------------------------
print("\nDrawing charts...")

# 5.1 Correlation with 95% CI, discovery vs holdout
fig, ax = plt.subplots(figsize=(8, 4.2))
for off, p in ((-0.14, DISC), (0.14, HOLD)):
    m = main[main.period == p].set_index(["freq", "horizon"]).loc[PAIRS]
    x = np.arange(len(PAIRS)) + off
    ax.errorbar(x, m.r, yerr=[m.r - m.ci_low, m.ci_high - m.r], fmt="o", markersize=8,
                color=COLORS[p], elinewidth=2, label=PERIOD_LABEL[p])
    for xi, r, top in zip(x, m.r, m.ci_high):
        ax.annotate(f"{r:.3f}", (xi, top), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=TEXT_2)
ax.axhline(0, color=TEXT_2, linewidth=0.8)
ax.set_xticks(range(len(PAIRS)), [f"{h.capitalize()} {UNIT[f]}" for f, h in PAIRS])
ax.set_ylabel("Spearman correlation (95% CI)")
ax.set_title("Sentiment vs. tech-stock return", pad=28)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2)
save(fig, "tech_1_correlation_by_horizon.png")

# 5.2 Average same-period return by quintile, weekly and monthly
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"wspace": 0.18})
for ax, f in zip(axes, ["weekly", "monthly"]):
    for off, p in ((-0.19, DISC), (0.19, HOLD)):
        q = quint[(quint.freq == f) & (quint.period == p)]
        ax.bar(q.quintile + off, q["same_ret_pct"], width=0.35, color=COLORS[p], label=PERIOD_LABEL[p])
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_title(f"Same-{UNIT[f]} return")
    ax.set_xticks(range(1, 6), ["1\nMost\nnegative", "2", "3", "4", "5\nMost\npositive"])
    ax.set_xlabel("Sentiment quintile")
axes[0].set_ylabel("Average return (%)")
axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncols=2)
save(fig, "tech_2_return_by_quintile.png")

# 5.3 Same-week correlation year by year
fig, ax = plt.subplots(figsize=(8, 3.8))
y = by_year[(by_year.freq == "weekly") & by_year.r.notna()]
for p, sel in ((DISC, y.year < 2016), (HOLD, y.year >= 2016)):
    s = y[sel]
    ax.errorbar(s.year, s.r, yerr=[s.r - s.ci_low, s.ci_high - s.r], fmt="o", markersize=7,
                color=COLORS[p], elinewidth=2, label=PERIOD_LABEL[p])
ax.axhline(0, color=TEXT_2, linewidth=0.8)
ax.set_xticks(range(2009, 2021))
ax.set_title("Sentiment vs. same-week return, by year", pad=28)
ax.set_ylabel("Spearman correlation (95% CI)")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2)
save(fig, "tech_3_weekly_by_year.png")

# 5.4 Same-period correlation with and without price-recap headlines
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, check, title in zip(axes, ["main result", "no price-recap headlines"],
                            ["All headlines", "Without price-recap headlines"]):
    for off, p in ((-0.19, DISC), (0.19, HOLD)):
        m = rob[(rob["check"] == check) & (rob.horizon == "same") & (rob.period == p)].set_index("freq").loc[FREQS]
        bars = ax.bar(np.arange(3) + off, m.r, width=0.35, color=COLORS[p], label=PERIOD_LABEL[p])
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8, color=TEXT_2)
    ax.set_xticks(range(3), [f"Same {UNIT[f]}" for f in FREQS])
    ax.set_title(title)
axes[0].set_ylabel("Spearman correlation")
axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncols=2)
save(fig, "tech_4_without_price_recaps.png")

print("\nDone. Tables in results/, charts in charts/.")
