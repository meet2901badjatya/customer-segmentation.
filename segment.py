# customer segmentation on Online Retail II
#   1. clean the transactions
#   2. RFM (recency, frequency, monetary) for every customer
#   3. k-means on year 1, pick k with elbow + silhouette
#   4. check the year 1 segments against what customers actually did in year 2
#   5. rerun on all the data to get the final customer list for the business
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pyreadr  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.parse_math": False})

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "online_retail_II.csv.gz"
OUT = ROOT / "results"
CHARTS = OUT / "charts"
SEED = 42
K_RANGE = range(2, 9)

# stock codes that are not products (postage, fees, manual adjustments, tests, vouchers)
NOT_PRODUCTS = {"POST", "DOT", "M", "m", "C2", "D", "S", "BANK CHARGES", "ADJUST", "AMAZONFEE",
                "PADS", "B", "TEST001", "TEST002", "CRUK"}

YEAR1_START, CUTOFF, YEAR2_END = pd.Timestamp("2009-12-01"), pd.Timestamp("2010-12-01"), pd.Timestamp("2011-12-01")
COLORS = ["#1b6ca8", "#e07b39", "#3a9d5d", "#b8405e", "#7d5ba6", "#8c8c8c"]


# the UCI site needs a browser download, so the data comes from the copy inside the onlineretail2 R package
# on GitHub (same 1,067,371 rows), pinned to one commit so the numbers don't change
DATA_REPO = "https://github.com/allanvc/onlineretail2"
DATA_COMMIT = "35b2729b7bb4c46831cb4fb4efde29edd3a8dd7e"


def get_data():
    if RAW.exists():
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", DATA_REPO, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", DATA_COMMIT], check=True)
        df = pyreadr.read_r(str(Path(tmp) / "data" / "onlineretail2.rda"))["onlineretail2"]
    df.to_csv(RAW, index=False)
    print(f"downloaded {len(df):,} rows to data/raw/")


def clean(df):
    steps = [("raw rows", len(df))]
    df = df.drop_duplicates()
    steps.append(("after removing exact duplicate rows", len(df)))
    df = df[df["CustomerID"].notna()]
    steps.append(("after removing rows with no customer ID", len(df)))
    df = df[~df["Invoice"].str.startswith(("C", "A"))]
    steps.append(("after removing cancellations (C) and bad-debt adjustments (A)", len(df)))
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    steps.append(("after removing zero or negative quantity/price", len(df)))
    df = df[~df["StockCode"].isin(NOT_PRODUCTS) & ~df["StockCode"].str.startswith("gift_")]
    steps.append(("after removing postage, fees and other non-product codes", len(df)))
    df = df.assign(Revenue=df["Quantity"] * df["Price"], CustomerID=df["CustomerID"].astype(int))
    log = pd.DataFrame(steps, columns=["step", "rows"])
    return df, log


def rfm(df, snapshot):
    g = df.groupby("CustomerID").agg(last=("InvoiceDate", "max"), frequency=("Invoice", "nunique"),
                                     monetary=("Revenue", "sum"), country=("Country", "first"))
    g["recency"] = (snapshot - g["last"]).dt.days
    return g[["recency", "frequency", "monetary", "country"]]


def scale(g):
    # RFM is very skewed (18 customers spent over 100x the median), so log first, then z-scores
    return StandardScaler().fit_transform(np.log1p(g[["recency", "frequency", "monetary"]]))


def choose_k(X):
    rows = []
    for k in K_RANGE:
        km = KMeans(k, n_init=20, random_state=SEED).fit(X)
        rows.append({"k": k, "inertia": round(km.inertia_, 1), "silhouette": round(silhouette_score(X, km.labels_), 3),
                     "davies_bouldin": round(davies_bouldin_score(X, km.labels_), 3)})
    return pd.DataFrame(rows)


def name_segments(g, labels):
    # name each cluster from its median recency / frequency / spend compared with everyone
    prof = g.assign(seg=labels).groupby("seg")[["recency", "frequency", "monetary"]].median()
    names = {}
    best = prof["monetary"].idxmax()
    names[best] = "Champions"
    rest = prof.drop(best)
    lost = rest["recency"].idxmax()
    names[lost] = "Lapsed"
    rest = rest.drop(lost)
    # of the last two: more orders but longer since the last one = regulars going quiet,
    # the other one bought recently but only a few times = new or occasional buyers
    regular = rest["frequency"].idxmax()
    names[regular] = "At-risk regulars"
    for s in rest.index:
        if s != regular:
            names[s] = "New or occasional"
    return names


ORDER = ["Champions", "At-risk regulars", "New or occasional", "Lapsed"]
ACTIONS = {
    "Champions": "Protect: account manager, early access to new ranges, volume pricing. Losing one hurts the most.",
    "At-risk regulars": "Re-engage now: they have ordered several times but gone quiet. Reorder reminders and a targeted offer.",
    "New or occasional": "Convert: give them a reason to place the next order soon and cross-sell related products.",
    "Lapsed": "Win back the higher spenders with one targeted offer, then stop spending on the rest.",
}


def eta_squared(values, groups):
    # share of the variance in `values` explained by the groups (same idea as in ANOVA)
    df = pd.DataFrame({"v": values, "g": groups})
    grand = df["v"].mean()
    between = df.groupby("g")["v"].agg(lambda s: len(s) * (s.mean() - grand) ** 2).sum()
    total = ((df["v"] - grand) ** 2).sum()
    return between / total


def rfm_score_baseline(g, k):
    # the classic way: score R, F and M from 1 to 5 by quintile, add them up, then cut into k groups
    r = pd.qcut(g["recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    f = pd.qcut(g["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    m = pd.qcut(g["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    total = r + f + m
    return pd.qcut(total.rank(method="first"), k, labels=False)


def main():
    get_data()
    OUT.mkdir(exist_ok=True)
    CHARTS.mkdir(exist_ok=True)
    raw = pd.read_csv(RAW, parse_dates=["InvoiceDate"], dtype={"Invoice": str, "StockCode": str})
    df, log = clean(raw)
    log.to_csv(OUT / "data_quality.csv", index=False)
    print(log.to_string(index=False))
    print(f"customers: {df['CustomerID'].nunique():,}, revenue: GBP {df['Revenue'].sum():,.0f}, "
          f"{df['InvoiceDate'].min():%d %b %Y} to {df['InvoiceDate'].max():%d %b %Y}")

    # ---- step 1: build on year 1 only (Dec 2009 - Nov 2010) ----
    y1 = df[(df["InvoiceDate"] >= YEAR1_START) & (df["InvoiceDate"] < CUTOFF)]
    g1 = rfm(y1, CUTOFF)
    X1 = scale(g1)
    ksel = choose_k(X1)
    ksel.to_csv(OUT / "k_selection.csv", index=False)
    print("\nchoosing k (year 1 customers: %s)" % f"{len(g1):,}")
    print(ksel.to_string(index=False))
    k = int(ksel[ksel["k"] >= 3].sort_values("silhouette", ascending=False).iloc[0]["k"])
    print(f"picked k = {k} (best silhouette once k >= 3; k = 2 just splits active vs inactive)")

    km1 = KMeans(k, n_init=20, random_state=SEED).fit(X1)
    names1 = name_segments(g1, km1.labels_)
    g1["segment"] = [names1[s] for s in km1.labels_]

    # stability: refit on 20 bootstrap samples, label everyone, compare with the main labels
    rng = np.random.default_rng(SEED)
    aris = []
    for _ in range(20):
        idx = rng.choice(len(X1), len(X1), replace=True)
        kb = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(X1[idx])
        aris.append(adjusted_rand_score(km1.labels_, kb.predict(X1)))
    stab = pd.DataFrame({"bootstrap": range(1, 21), "adjusted_rand_index": np.round(aris, 3)})
    stab.to_csv(OUT / "stability.csv", index=False)
    print(f"\nstability over 20 bootstrap refits: mean ARI {np.mean(aris):.2f} (min {np.min(aris):.2f})")

    # ---- step 2: what did each year 1 segment do in year 2 (Dec 2010 - Nov 2011)? ----
    y2 = df[(df["InvoiceDate"] >= CUTOFF) & (df["InvoiceDate"] < YEAR2_END)]
    y2rev = y2.groupby("CustomerID")["Revenue"].sum()
    g1["y2_revenue"] = g1.index.map(y2rev).fillna(0)
    g1["came_back"] = g1["y2_revenue"] > 0
    hold = g1.groupby("segment").agg(customers=("recency", "size"), y1_median_spend=("monetary", "median"),
                                     y2_came_back=("came_back", "mean"), y2_avg_revenue=("y2_revenue", "mean"),
                                     y2_revenue=("y2_revenue", "sum")).reindex(ORDER)
    hold["share_of_y2_revenue"] = hold["y2_revenue"] / hold["y2_revenue"].sum()
    hold["share_of_customers"] = hold["customers"] / hold["customers"].sum()
    hold.round(3).to_csv(OUT / "holdout_year2_by_segment.csv")
    print("\nyear 1 segments vs year 2 behaviour")
    print(hold.round(3).to_string())

    # compare with the classic RFM-score method using the same number of groups
    base = rfm_score_baseline(g1, k)
    target = np.log1p(g1["y2_revenue"])
    comp = pd.DataFrame([
        {"method": f"k-means on log RFM (k={k})", "eta_sq_y2_log_revenue": eta_squared(target, g1["segment"]),
         "eta_sq_came_back": eta_squared(g1["came_back"].astype(float), g1["segment"])},
        {"method": f"RFM score quintiles ({k} groups)", "eta_sq_y2_log_revenue": eta_squared(target, base),
         "eta_sq_came_back": eta_squared(g1["came_back"].astype(float), base)},
    ]).round(3)
    comp.to_csv(OUT / "method_comparison.csv", index=False)
    print("\nhow much of year 2 behaviour each method explains (eta squared)")
    print(comp.to_string(index=False))

    # ---- step 3: final segments on all the data, for the business ----
    snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    g = rfm(df, snapshot)
    X = scale(g)
    km = KMeans(k, n_init=20, random_state=SEED).fit(X)
    names = name_segments(g, km.labels_)
    g["segment"] = [names[s] for s in km.labels_]
    prof = g.groupby("segment").agg(customers=("recency", "size"), median_recency_days=("recency", "median"),
                                    median_orders=("frequency", "median"), median_spend=("monetary", "median"),
                                    revenue=("monetary", "sum")).reindex(ORDER)
    prof["share_of_customers"] = prof["customers"] / prof["customers"].sum()
    prof["share_of_revenue"] = prof["revenue"] / prof["revenue"].sum()
    prof["action"] = [ACTIONS[s] for s in prof.index]
    prof.round(3).to_csv(OUT / "segment_profiles.csv")
    g.reset_index().round(2).to_csv(OUT / "customer_segments.csv", index=False)
    print(f"\nfinal segments (all data, snapshot {snapshot:%d %b %Y}, {len(g):,} customers)")
    print(prof.drop(columns="action").round(3).to_string())

    summary = {
        "raw_rows": int(log["rows"].iloc[0]), "clean_rows": int(log["rows"].iloc[-1]),
        "customers": int(len(g)), "revenue_gbp": round(float(df["Revenue"].sum()), 2),
        "year1_customers": int(len(g1)), "k": k,
        "silhouette_k": float(ksel.loc[ksel["k"] == k, "silhouette"].iloc[0]),
        "stability_mean_ari": round(float(np.mean(aris)), 3),
        "snapshot": f"{snapshot:%Y-%m-%d}",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    charts(ksel, k, g, prof, hold, comp)
    print("\ncharts saved to results/charts")


def charts(ksel, k, g, prof, hold, comp):
    col = dict(zip(ORDER, COLORS))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ksel["k"], ksel["inertia"], "o-", color="#1b6ca8")
    ax[0].set(title="Elbow: within-cluster spread", xlabel="k (number of segments)", ylabel="inertia")
    ax[1].plot(ksel["k"], ksel["silhouette"], "o-", color="#e07b39")
    ax[1].axvline(k, color="#999", ls="--", lw=1)
    ax[1].set(title="Silhouette score (higher = cleaner groups)", xlabel="k", ylabel="silhouette")
    fig.tight_layout()
    fig.savefig(CHARTS / "choosing_k.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    s = g.sample(min(3000, len(g)), random_state=SEED)
    for seg in ORDER:
        p = s[s["segment"] == seg]
        ax.scatter(p["recency"], p["monetary"], s=8, alpha=0.55, color=col[seg], label=seg)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:,.0f}" if v < 1000 else (f"{v / 1000:,.0f}k" if v < 1e6 else f"{v / 1e6:,.0f}M")))
    ax.set(xlabel="days since last order", ylabel="total spend, GBP (log scale)", title="Customers by segment (3,000 sampled)")
    ax.legend(frameon=True, framealpha=0.9, markerscale=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(CHARTS / "segments_scatter.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(ORDER))
    ax.bar(x - 0.2, prof["share_of_customers"] * 100, 0.4, color="#9fb7cc", label="% of customers")
    ax.bar(x + 0.2, prof["share_of_revenue"] * 100, 0.4, color="#1b6ca8", label="% of revenue")
    for i, (c, r) in enumerate(zip(prof["share_of_customers"], prof["share_of_revenue"])):
        ax.text(i - 0.2, c * 100 + 1, f"{c:.0%}", ha="center", fontsize=9)
        ax.text(i + 0.2, r * 100 + 1, f"{r:.0%}", ha="center", fontsize=9)
    ax.set_xticks(x, ORDER)
    ax.set(ylabel="%", title="Share of customers vs share of revenue (Dec 2009 - Dec 2011)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(CHARTS / "customers_vs_revenue.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].bar(ORDER, hold["y2_came_back"] * 100, color=[col[s] for s in ORDER])
    for i, v in enumerate(hold["y2_came_back"]):
        ax[0].text(i, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=9)
    ax[0].set(title="Ordered again in year 2", ylabel="% of customers", ylim=(0, 105))
    ax[1].bar(ORDER, hold["y2_avg_revenue"], color=[col[s] for s in ORDER])
    for i, v in enumerate(hold["y2_avg_revenue"]):
        ax[1].text(i, v * 1.02, f"{v:,.0f}", ha="center", fontsize=9)
    ax[1].set(title="Average year 2 spend per customer (GBP)")
    for a in ax:
        a.tick_params(axis="x", labelsize=8)
    fig.suptitle("Segments built on year 1 only, checked against year 2", fontsize=11)
    fig.tight_layout()
    fig.savefig(CHARTS / "year2_check.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
