"""
Primetrade.ai — Trader Performance vs Market Sentiment Analysis
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import warnings

warnings.filterwarnings("ignore")

CHARTS = "charts"
if not os.path.exists(CHARTS):
    os.makedirs(CHARTS)

SEED = 42
np.random.seed(SEED)

# Consistent visual style
plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "font.family": "DejaVu Sans",
})
FEAR_COLOR = "#E63946"
GREED_COLOR = "#2A9D8F"
PALETTE = {"Fear": FEAR_COLOR, "Greed": GREED_COLOR}

print("=" * 60)
print("  PRIMETRADE.AI — TRADER vs SENTIMENT ANALYSIS")
print("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/6] Loading Datasets...")
sentiment_df = pd.read_csv("data/fear_greed_index.csv")
trades_df = pd.read_csv("data/historical_data.csv")

# Clean sentiment
def map_sentiment(c):
    c = str(c).lower()
    if 'fear' in c: return 'Fear'
    if 'greed' in c: return 'Greed'
    return 'Neutral'

sentiment_df['Classification'] = sentiment_df['classification'].apply(map_sentiment)
sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])

# Clean trades
# Assuming 'Timestamp' is Unix ms. If it fails, fallback to Timestamp IST
try:
    trades_df['time'] = pd.to_datetime(trades_df['Timestamp'], unit='ms')
except:
    trades_df['time'] = pd.to_datetime(trades_df['Timestamp IST'])

trades_df['date'] = trades_df['time'].dt.normalize()
trades_df['Closed PnL'] = pd.to_numeric(trades_df['Closed PnL'], errors='coerce').fillna(0)
trades_df['Size USD'] = pd.to_numeric(trades_df['Size USD'], errors='coerce').fillna(0)

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA ALIGNMENT
# ─────────────────────────────────────────────────────────────────────────────
print("[2/6] Merging Datasets...")
merged = trades_df.merge(
    sentiment_df[["date", "Classification", "value"]],
    on="date", how="inner"
)

# For contrast analysis, keep only Fear and Greed days
merged = merged[merged.Classification.isin(["Fear", "Greed"])].copy()

print(f"  Rows after inner join (Fear/Greed only): {len(merged):,}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("[3/6] Engineering Features...")
# Daily metrics per trader
daily = (
    merged.groupby(["Account", "date", "Classification"])
    .agg(
        daily_pnl     = ("Closed PnL", "sum"),
        n_trades      = ("Closed PnL", "count"),
        avg_size_usd  = ("Size USD", "mean"),
        wins          = ("Closed PnL", lambda x: (x > 0).sum()),
        losses        = ("Closed PnL", lambda x: (x <= 0).sum()),
        long_trades   = ("Side", lambda x: (x.astype(str).str.contains("Long", na=False)).sum()),
        short_trades  = ("Side", lambda x: (x.astype(str).str.contains("Short", na=False)).sum()),
    )
    .reset_index()
)
daily["win_rate"]      = daily["wins"] / daily["n_trades"]
daily["long_short_r"]  = (daily["long_trades"] + 0.01) / (daily["short_trades"] + 0.01)
daily["is_winner"]     = (daily["daily_pnl"] > 0).astype(int)

# Trader-level aggregates (for segmentation)
trader_agg = (
    daily.groupby("Account")
    .agg(
        total_pnl     = ("daily_pnl", "sum"),
        avg_daily_pnl = ("daily_pnl", "mean"),
        pnl_std       = ("daily_pnl", "std"),
        avg_size      = ("avg_size_usd", "mean"),
        avg_trades    = ("n_trades", "mean"),
        overall_wr    = ("win_rate", "mean"),
        total_days    = ("date", "nunique"),
    )
    .reset_index()
)
trader_agg["pnl_std"]    = trader_agg["pnl_std"].fillna(0)

# Filter out minimal activity traders for clearer insights
trader_agg = trader_agg[trader_agg['total_days'] > 0].copy()
daily = daily[daily['Account'].isin(trader_agg['Account'])].copy()

print(f"  Aggregated Active Traders: {len(trader_agg):,}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. PART B — ANALYSIS & CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("[4/6] Generating Behavioral Analysis Charts...")

# ── 4.1 PnL / Win-rate by sentiment ────────────────────────────────────────
sent_perf = (
    daily.groupby("Classification")
    .agg(
        median_pnl = ("daily_pnl", "median"),
        mean_pnl   = ("daily_pnl", "mean"),
        mean_wr    = ("win_rate", "mean"),
        n_obs      = ("daily_pnl", "count"),
    )
    .reset_index()
)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Performance Metrics: Fear vs Greed Days", fontsize=14, fontweight="bold")

axes[0].bar(sent_perf.Classification, sent_perf.median_pnl, color=[PALETTE[c] for c in sent_perf.Classification], width=0.5)
axes[0].set_title("Median Daily PnL ($)")
for i, (_, row) in enumerate(sent_perf.iterrows()):
    axes[0].text(i, row.median_pnl + (abs(row.median_pnl)*0.05 + 1), f"${row.median_pnl:.2f}", ha="center", fontsize=11, fontweight="bold")

axes[1].bar(sent_perf.Classification, sent_perf.mean_wr * 100, color=[PALETTE[c] for c in sent_perf.Classification], width=0.5)
axes[1].set_title("Average Win Rate (%)")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
for i, (_, row) in enumerate(sent_perf.iterrows()):
    axes[1].text(i, row.mean_wr*100 + 0.4, f"{row.mean_wr*100:.1f}%", ha="center", fontsize=11, fontweight="bold")

# PnL distribution violin - filter extreme outliers for visibility
q1, q3 = daily.daily_pnl.quantile([0.05, 0.95])
sns.violinplot(ax=axes[2], data=daily[daily.daily_pnl.between(q1, q3)], x="Classification", y="daily_pnl", palette=PALETTE, order=["Fear", "Greed"])
axes[2].set_title("Daily PnL Distribution (Filtered)")
axes[2].axhline(0, color="black", lw=0.8, ls="--")

plt.tight_layout()
plt.savefig(f"{CHARTS}/01_performance_by_sentiment.png", bbox_inches="tight")
plt.close()

# ── 4.2 Behavior changes ──────────────────────────────────────────────────
sent_beh = (
    daily.groupby("Classification")
    .agg(
        avg_n_trades  = ("n_trades", "mean"),
        avg_long_r    = ("long_short_r", "median"),
        avg_size      = ("avg_size_usd", "median"),
    )
    .reset_index()
)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Trader Behavior: Fear vs Greed Days", fontsize=14, fontweight="bold")
metrics = [
    ("avg_n_trades",  "Avg Trades/Day",   ""),
    ("avg_long_r",    "Long/Short Ratio",  ""),
    ("avg_size",      "Median Trade Size ($)", "$"),
]
for ax, (col, label, prefix) in zip(axes, metrics):
    bars = ax.bar(sent_beh.Classification, sent_beh[col], color=[PALETTE[c] for c in sent_beh.Classification], width=0.5)
    ax.set_title(label)
    for bar, val in zip(bars, sent_beh[col]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (bar.get_height()*0.02 + 0.1), f"{prefix}{val:.2f}", ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{CHARTS}/02_behavior_by_sentiment.png", bbox_inches="tight")
plt.close()


# ── 4.3 Trader segmentation ───────────────────────────────────────────────
# Define Size Tiers
trader_agg["size_tier"] = pd.qcut(trader_agg["avg_size"], q=3, labels=["Small", "Medium", "LargeSize"], duplicates='drop')
trader_agg["freq_tier"] = pd.qcut(trader_agg["avg_trades"], q=3, labels=["Infrequent", "Moderate", "Frequent"], duplicates='drop')

trader_agg["consistency"] = np.where(
    (trader_agg["overall_wr"] >= 0.50) & (trader_agg["total_pnl"] > 0), "Winner", "Loser"
)

daily = daily.merge(trader_agg[["Account", "size_tier", "freq_tier", "consistency"]], on="Account", how="left")

size_sent = daily.groupby(["size_tier", "Classification"])["daily_pnl"].median().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Segment Analysis", fontsize=14, fontweight="bold")

sns.barplot(ax=axes[0], data=size_sent, x="size_tier", y="daily_pnl", hue="Classification", palette=PALETTE)
axes[0].set_title("Median PnL by Position Size × Sentiment")
axes[0].set_ylabel("Median Daily PnL ($)")

freq_sent = daily.groupby(["freq_tier", "Classification"])["daily_pnl"].median().reset_index()
sns.barplot(ax=axes[1], data=freq_sent, x="freq_tier", y="daily_pnl", hue="Classification", palette=PALETTE)
axes[1].set_title("Median PnL by Frequency × Sentiment")

cons_counts = trader_agg["consistency"].value_counts()
colors_cons = {"Winner": GREED_COLOR, "Loser": FEAR_COLOR}
axes[2].pie(cons_counts.values, labels=cons_counts.index, colors=[colors_cons.get(l, '#ccc') for l in cons_counts.index], autopct="%1.1f%%")
axes[2].set_title("Trader Consistency Profiles")

plt.tight_layout()
plt.savefig(f"{CHARTS}/03_segment_analysis.png", bbox_inches="tight")
plt.close()

# ── 4.4 Day of Week Heatmap ──────────────────────────────────────────────
daily["dow"] = pd.to_datetime(daily["date"]).dt.day_name()
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
pivot = daily.groupby(["dow", "Classification"])["daily_pnl"].median().unstack("Classification").reindex(dow_order).fillna(0)

fig, ax = plt.subplots(figsize=(8, 5))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0, linewidths=0.5, ax=ax)
ax.set_title("Median Daily PnL by Day of Week × Sentiment")
plt.tight_layout()
plt.savefig(f"{CHARTS}/04_pnl_heatmap.png", bbox_inches="tight")
plt.close()

# ── 4.5 Trade Size Distribution ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
for sentiment, color in PALETTE.items():
    subset = merged[merged.Classification == sentiment]["Size USD"]
    subset = subset[subset < subset.quantile(0.95)] # Filter giant whales for plot
    ax.hist(subset, bins=40, alpha=0.55, color=color, label=sentiment, density=True)
ax.set_title("Trade Size USD Distribution (95th Percentile): Fear vs Greed")
ax.legend()
plt.tight_layout()
plt.savefig(f"{CHARTS}/05_size_distribution.png", bbox_inches="tight")
plt.close()

# ── 4.6 Cumulative PnL ───────────────────────────────────────────────────
daily_total = daily.groupby(["date", "Classification"])["daily_pnl"].sum().reset_index().sort_values("date")
fig, ax = plt.subplots(figsize=(12, 5))
for sent, color in PALETTE.items():
    sub = daily_total[daily_total.Classification == sent].copy()
    sub["cumulative"] = sub["daily_pnl"].cumsum()
    ax.plot(sub["date"], sub["cumulative"], color=color, label=sent, lw=2)
ax.set_title("Cumulative Aggregate PnL on Fear vs Greed Days")
ax.legend()
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(f"{CHARTS}/06_cumulative_pnl.png", bbox_inches="tight")
plt.close()

# ── 4.7 Winner/Loser Comparison ──────────────────────────────────────────
winners = daily[daily.consistency == "Winner"]
losers  = daily[daily.consistency == "Loser"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Winners vs Losers — Behavior by Sentiment", fontsize=13, fontweight="bold")
for ax, (seg, df, title) in zip(axes, [("Winner", winners, "Winners"), ("Loser", losers, "Losers")]):
    seg_beh = df.groupby("Classification").agg(avg_sz=("avg_size_usd","median"), avg_wr=("win_rate","mean")).reset_index()
    x = np.arange(len(seg_beh))
    w = 0.3
    ax.bar(x - w/2, seg_beh["avg_sz"], w, color=[PALETTE[c] for c in seg_beh.Classification])
    ax2 = ax.twinx()
    ax2.bar(x + w/2, seg_beh["avg_wr"]*100, w, alpha=0.6, hatch="//", color=[PALETTE[c] for c in seg_beh.Classification])
    ax.set_xticks(x); ax.set_xticklabels(seg_beh.Classification)
    ax.set_ylabel("Median Size USD")
    ax2.set_ylabel("Win Rate (%)")
    ax.set_title(title)
plt.tight_layout()
plt.savefig(f"{CHARTS}/07_winners_losers_comparison.png", bbox_inches="tight")
plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 5. PREDICTIVE MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("[5/6] Training Predictive Model...")
model_df = daily.copy().sort_values(["Account", "date"])
model_df["next_day_winner"] = model_df.groupby("Account")["is_winner"].shift(-1)
model_df = model_df.dropna(subset=["next_day_winner"])
model_df["sent_enc"] = (model_df["Classification"] == "Greed").astype(int)

features = ["daily_pnl", "n_trades", "avg_size_usd", "win_rate", "long_short_r", "sent_enc"]
X = model_df[features]
y = model_df["next_day_winner"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED, class_weight="balanced", n_jobs=-1)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
print(f"  RF Model ROC-AUC: {auc:.3f}")

importances = pd.Series(clf.feature_importances_, index=features).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
importances.plot.barh(ax=ax, color="#264653")
ax.set_title(f"Feature Importances for Next-Day Profitability (AUC={auc:.3f})")
plt.tight_layout()
plt.savefig(f"{CHARTS}/08_feature_importance.png", bbox_inches="tight")
plt.close()

print("\n[6/6] SUMMARY")
print("="*60)
print(f"  Win Rate (All) — Fear: {daily[daily.Classification=='Fear'].win_rate.mean():.1%} | Greed: {daily[daily.Classification=='Greed'].win_rate.mean():.1%}")
print(f"  Med PnL (All)  — Fear: ${daily[daily.Classification=='Fear'].daily_pnl.median():.2f} | Greed: ${daily[daily.Classification=='Greed'].daily_pnl.median():.2f}")
print("="*60)
print("Analysis complete. All charts saved to /charts/\n")
