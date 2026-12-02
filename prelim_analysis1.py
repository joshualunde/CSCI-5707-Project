"""
Preliminary analysis: daily headline sentiment vs daily stock returns.

Study design
    Discovery period: before 2016  -> preliminary results (default)
    Holdout period:   2016 onward  -> set RUN_HOLDOUT = True once the
                                      preliminary results are written up

Run AFTER sql/01_prelim_analysis.sql has built the tables:
    pip install pandas matplotlib sqlalchemy psycopg2-binary
    python prelim_analysis.py

Uses: sentiment_returns (view), daily_returns, daily_sentiment, sentiment_headlines
Outputs: results/*.csv and charts/*.png
"""
import math
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
from sqlalchemy import create_engine

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/csci5707")
SPLIT_DATE = pd.Timestamp("2016-01-01")
RUN_HOLDOUT = False         # keep False for the preliminary report
EXAMPLE_TICKER = "AAPL"     # ticker for the price-vs-sentiment example chart
MIN_NEWS_DAYS = 30          # per-ticker stats need at least this many days with news
DISC, HOLD = "pre-2016", "post-2016"

os.makedirs("charts", exist_ok=True)
os.makedirs("results", exist_ok=True)
engine = create_engine(DB_URL)


def query(sql):
    return pd.read_sql(sql, engine)


# ---------------------------------------------------------------
# Chart style (one consistent look for every figure)
# ---------------------------------------------------------------
BLUE, ORANGE = "#257de0", "#f47230"                  # categorical series 1, 2
POS, NEG, NEUTRAL = "#257de0", "#ec4647", "#bdbdbd"  # sentiment polarity
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "text.color": TEXT,
    "legend.frameon": False,
})


def spearman(x, y):
    """Spearman correlation with an approximate two-sided p-value (fine for large n)."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(d)
    if n < 10:
        return float("nan"), float("nan"), n
    r = d["x"].corr(d["y"], method="spearman")
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    return r, math.erfc(abs(t) / math.sqrt(2)), n


def save(fig, name):
    path = os.path.join("charts", name)
    fig.savefig(path)
    plt.close(fig)
    print("  saved", path)


def mark_split(ax):
    """Dashed line at the discovery/holdout split on a time axis."""
    ax.axvline(SPLIT_DATE, color=TEXT_2, linestyle="--", linewidth=1)
    ax.annotate("Discovery ← | → Holdout", xy=(SPLIT_DATE, 1), xycoords=("data", "axes fraction"),
                xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, color=TEXT_2)


def fmt(v):
    return f"{v:.4g}"


# ---------------------------------------------------------------
# 1. Load data from PostgreSQL
# ---------------------------------------------------------------
print("Loading data...")
df = query("SELECT * FROM sentiment_returns")
df["day"] = pd.to_datetime(df["day"])

monthly = query("""
    SELECT date_trunc('month', date AT TIME ZONE 'America/New_York')::date AS month,
           sentiment, COUNT(*) AS n
    FROM sentiment_headlines
    GROUP BY 1, 2 ORDER BY 1
""")
monthly["month"] = pd.to_datetime(monthly["month"])

example = query(f"""
    SELECT r.day, r.close, s.avg_sentiment
    FROM daily_returns r LEFT JOIN daily_sentiment s USING (ticker, day)
    WHERE r.ticker = '{EXAMPLE_TICKER}'
    ORDER BY r.day
""")
example["day"] = pd.to_datetime(example["day"])

disc = df[df["period"] == DISC]
print(f"  Discovery period: {len(disc):,} ticker-days with news across {disc.ticker.nunique():,} tickers")

# ---------------------------------------------------------------
# 2. Statistics (discovery period)
# ---------------------------------------------------------------
lags = {"Same day": "ret", "Next day": "next_ret", "Day after next": "next2_ret"}

# 2a. Correlation by lag
rows = []
for label, col in lags.items():
    r, p, n = spearman(disc["avg_sentiment"], disc[col])
    rows.append({"lag": label, "spearman_r": r, "p_value": p, "n": n})
corr_by_lag = pd.DataFrame(rows)
print("\nSpearman correlation of daily sentiment with returns (pre-2016):")
print(corr_by_lag.to_string(index=False, float_format=fmt))
corr_by_lag.to_csv("results/corr_by_lag_pre2016.csv", index=False)

# 2b. Average return by sentiment quintile
q = disc.assign(quintile=pd.qcut(disc["avg_sentiment"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]))
quintiles = (q.groupby("quintile", observed=True)
              .agg(n=("ret", "size"),
                   avg_sentiment=("avg_sentiment", "mean"),
                   same_day_ret_pct=("ret", lambda s: s.mean() * 100),
                   next_day_ret_pct=("next_ret", lambda s: s.mean() * 100)))
print("\nAverage return (%) by sentiment quintile (pre-2016):")
print(quintiles.to_string(float_format=lambda v: f"{v:.3f}"))
quintiles.to_csv("results/quintiles_pre2016.csv")

# 2c. Per-ticker correlations
per_ticker = []
for t, g in disc.groupby("ticker"):
    if len(g) < MIN_NEWS_DAYS:
        continue
    r0, p0, n = spearman(g["avg_sentiment"], g["ret"])
    r1, p1, _ = spearman(g["avg_sentiment"], g["next_ret"])
    per_ticker.append({"ticker": t, "news_days": n, "same_day_r": r0, "same_day_p": p0,
                       "next_day_r": r1, "next_day_p": p1})
per_ticker = pd.DataFrame(per_ticker, columns=["ticker", "news_days", "same_day_r", "same_day_p",
                                               "next_day_r", "next_day_p"]).sort_values("same_day_r")
per_ticker.to_csv("results/per_ticker_pre2016.csv", index=False)
if len(per_ticker):
    print(f"\nTickers with ≥{MIN_NEWS_DAYS} news days: {len(per_ticker):,}")
    print(f"  positive same-day correlation: {(per_ticker['same_day_r'] > 0).mean():.0%}")
    print(f"  positive next-day correlation: {(per_ticker['next_day_r'] > 0).mean():.0%}")
    print(f"  median same-day r: {per_ticker['same_day_r'].median():.3f}, "
          f"median next-day r: {per_ticker['next_day_r'].median():.3f}")

# ---------------------------------------------------------------
# 3. Charts
# ---------------------------------------------------------------
print("\nDrawing charts...")
width = 0.36

# 3.1 Headline volume and sentiment mix over time (both periods: coverage only)
pivot = (monthly.pivot(index="month", columns="sentiment", values="n")
                .fillna(0)
                .reindex(columns=["negative", "neutral", "positive"], fill_value=0))
fig, ax = plt.subplots(figsize=(9, 4))
ax.stackplot(pivot.index, pivot["negative"], pivot["neutral"], pivot["positive"],
             colors=[NEG, NEUTRAL, POS], labels=["Negative", "Neutral", "Positive"],
             edgecolor="white", linewidth=0.5)
mark_split(ax)
ax.set_title("Headlines per month by FinBERT sentiment", pad=26)
ax.set_ylabel("Headlines")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3)
save(fig, "1_headlines_per_month.png")

# 3.2 Correlation by lag
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(corr_by_lag["lag"], corr_by_lag["spearman_r"], width=0.55, color=BLUE)
ax.bar_label(bars, labels=[f"{r:.3f}" for r in corr_by_lag["spearman_r"]],
             padding=2, fontsize=8, color=TEXT_2)
ax.axhline(0, color=TEXT_2, linewidth=0.8)
ax.set_ylabel("Spearman correlation")
ax.set_title("Sentiment vs. stock return by lag (pre-2016)")
save(fig, "2_corr_by_lag.png")

# 3.3 Average return by sentiment quintile
fig, ax = plt.subplots(figsize=(8, 4))
xs = range(len(quintiles))
for i, (col, label, color) in enumerate([("same_day_ret_pct", "Same-day return", BLUE),
                                         ("next_day_ret_pct", "Next-day return", ORANGE)]):
    ax.bar([x + (i - 0.5) * width for x in xs], quintiles[col], width=width - 0.03,
           color=color, label=label)
ax.axhline(0, color=TEXT_2, linewidth=0.8)
ax.set_xticks(list(xs), ["1\nMost negative", "2", "3", "4", "5\nMost positive"][:len(quintiles)])
ax.set_xlabel("Daily sentiment quintile")
ax.set_ylabel("Average return (%)")
ax.set_title("Average stock return by headline sentiment (pre-2016)")
ax.legend()
save(fig, "3_return_by_quintile.png")

# 3.4 Distribution of per-ticker correlations (histogram; too many tickers for one bar each)
if len(per_ticker) >= 5:
    fig, ax = plt.subplots(figsize=(8, 4))
    vals = pd.concat([per_ticker["same_day_r"], per_ticker["next_day_r"]]).dropna()
    bins = 30 if len(per_ticker) >= 100 else 12
    edges = pd.interval_range(vals.min(), vals.max() + 1e-9, periods=bins)
    edges = [e.left for e in edges] + [edges[-1].right]
    ax.hist(per_ticker["same_day_r"].dropna(), bins=edges, histtype="step", linewidth=2,
            color=BLUE, label="Same day")
    ax.hist(per_ticker["next_day_r"].dropna(), bins=edges, histtype="step", linewidth=2,
            color=ORANGE, label="Next day")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xlabel("Spearman correlation per ticker (sentiment vs. return)")
    ax.set_ylabel("Number of tickers")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"Per-ticker correlations, tickers with ≥{MIN_NEWS_DAYS} news days (pre-2016)")
    ax.legend()
    save(fig, "4_per_ticker_corr_distribution.png")

# 3.5 Example ticker: price (top) and weekly average sentiment (bottom), shared time axis
if len(example):
    weekly = example.set_index("day")["avg_sentiment"].resample("W").mean().dropna()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1], "hspace": 0.15})
    ax1.plot(example["day"], example["close"], color=BLUE, linewidth=1.6)
    ax1.set_ylabel("Adjusted close ($)")
    ax1.set_title(f"{EXAMPLE_TICKER}: price and headline sentiment", pad=16)
    mark_split(ax1)
    ax2.bar(weekly.index, weekly.values, width=5, color=[POS if v > 0 else NEG for v in weekly.values])
    ax2.axhline(0, color=TEXT_2, linewidth=0.8)
    ax2.axvline(SPLIT_DATE, color=TEXT_2, linestyle="--", linewidth=1)
    ax2.set_ylabel("Weekly avg\nsentiment")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, f"5_{EXAMPLE_TICKER.lower()}_price_vs_sentiment.png")

# ---------------------------------------------------------------
# 4. Holdout check (only when RUN_HOLDOUT = True)
# ---------------------------------------------------------------
if RUN_HOLDOUT:
    print("\n[Holdout] Do the pre-2016 relationships hold in 2016+?")
    rows = []
    for period in [DISC, HOLD]:
        d = df[df["period"] == period]
        for label, col in lags.items():
            r, p, n = spearman(d["avg_sentiment"], d[col])
            rows.append({"lag": label, "period": period, "spearman_r": r, "p_value": p, "n": n})
    holdout = pd.DataFrame(rows)
    print(holdout.to_string(index=False, float_format=fmt))
    holdout.to_csv("results/holdout_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    xs = range(len(lags))
    for i, (period, color, label) in enumerate([(DISC, BLUE, "Discovery (pre-2016)"),
                                                (HOLD, ORANGE, "Holdout (2016+)")]):
        vals = holdout[holdout["period"] == period].set_index("lag").reindex(lags.keys())["spearman_r"]
        bars = ax.bar([x + (i - 0.5) * width for x in xs], vals, width=width - 0.03,
                      color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8, color=TEXT_2)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xticks(list(xs), list(lags.keys()))
    ax.set_ylabel("Spearman correlation")
    ax.set_title("Does the relationship hold on new data?")
    ax.legend()
    save(fig, "6_holdout_comparison.png")

print("\nDone. Tables in results/, charts in charts/.")