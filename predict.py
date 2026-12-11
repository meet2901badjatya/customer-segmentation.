# machine learning step: will a customer order again next year?
#   features from year 1 (Dec 2009 - Nov 2010) -> did they order in year 2 (Dec 2010 - Nov 2011)?
#   compare logistic regression, a decision tree, random forest and gradient boosting against simple baselines,
#   tune with 5-fold cross-validation on the training set, report test AUC with a bootstrap confidence interval,
#   then score every customer at the end of the data for a "likely to lapse" list
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import segment as S

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.parse_math": False})

OUT, CHARTS, SEED = S.OUT, S.CHARTS, 42
FEATURES = ["recency", "frequency", "monetary", "tenure_days", "avg_order_value", "distinct_products",
            "active_months", "orders_per_month", "cancelled_orders", "is_uk"]
NICE = {"recency": "days since last order", "frequency": "number of orders", "monetary": "total spend",
        "tenure_days": "days since first order", "avg_order_value": "average order value",
        "distinct_products": "different products bought", "active_months": "months with an order",
        "orders_per_month": "orders per month", "cancelled_orders": "cancelled orders", "is_uk": "UK customer"}


def features(df, raw, start, end):
    # one row per customer, using only orders between start and end
    d = df[(df["InvoiceDate"] >= start) & (df["InvoiceDate"] < end)]
    g = d.groupby("CustomerID").agg(first=("InvoiceDate", "min"), last=("InvoiceDate", "max"),
                                    frequency=("Invoice", "nunique"), monetary=("Revenue", "sum"),
                                    distinct_products=("StockCode", "nunique"),
                                    active_months=("InvoiceDate", lambda s: s.dt.to_period("M").nunique()),
                                    country=("Country", "first"))
    g["recency"] = (end - g["last"]).dt.days
    g["tenure_days"] = (end - g["first"]).dt.days
    g["avg_order_value"] = g["monetary"] / g["frequency"]
    g["orders_per_month"] = g["frequency"] / np.maximum(g["tenure_days"] / 30.4, 1)
    g["is_uk"] = (g["country"] == "United Kingdom").astype(int)
    c = raw[raw["Invoice"].str.startswith("C") & raw["CustomerID"].notna()
            & (raw["InvoiceDate"] >= start) & (raw["InvoiceDate"] < end)]
    canc = c.groupby(c["CustomerID"].astype(int))["Invoice"].nunique()
    g["cancelled_orders"] = g.index.map(canc).fillna(0).astype(int)
    return g


def prep(X):
    # spend and counts are very skewed, so log them (trees don't care, logistic regression does)
    X = X.copy()
    for col in ["recency", "frequency", "monetary", "tenure_days", "avg_order_value", "distinct_products",
                "active_months", "cancelled_orders"]:
        X[col] = np.log1p(X[col])
    return X


def models():
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return {
        "Logistic regression": GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                            {"logisticregression__C": [0.01, 0.1, 1, 10]}, scoring="roc_auc", cv=cv),
        "Decision tree": GridSearchCV(DecisionTreeClassifier(random_state=SEED),
                                      {"max_depth": [2, 3, 4, 5, 6, 8], "min_samples_leaf": [10, 30, 60]}, scoring="roc_auc", cv=cv),
        "Random forest": GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                                      {"max_depth": [4, 6, 8, None], "min_samples_leaf": [5, 20]}, scoring="roc_auc", cv=cv),
        "Gradient boosting": GridSearchCV(HistGradientBoostingClassifier(random_state=SEED),
                                          {"learning_rate": [0.03, 0.1], "max_depth": [2, 3, 5], "max_iter": [100, 300]},
                                          scoring="roc_auc", cv=cv),
    }


def bootstrap_auc(y, p, n=1000):
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    raw = pd.read_csv(S.RAW, parse_dates=["InvoiceDate"], dtype={"Invoice": str, "StockCode": str})
    df, _ = S.clean(raw)

    X1 = features(df, raw, S.YEAR1_START, S.CUTOFF)
    y2 = df[(df["InvoiceDate"] >= S.CUTOFF) & (df["InvoiceDate"] < S.YEAR2_END)]
    y = X1.index.isin(y2["CustomerID"].unique()).astype(int)
    X = prep(X1[FEATURES])
    print(f"year 1 customers: {len(X):,}, came back in year 2: {y.mean():.1%}")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"train {len(Xtr):,} / test {len(Xte):,} (stratified, test set not used until the end)")

    rows, probs, fitted = [], {}, {}
    # baseline 1: recency only (more recent = more likely to come back)
    probs["Baseline: recency only"] = -Xte["recency"].values
    # baseline 2: the 4 k-means segments from segment.py, scored by each segment's came-back rate on the training set
    g1 = S.rfm(df[(df["InvoiceDate"] >= S.YEAR1_START) & (df["InvoiceDate"] < S.CUTOFF)], S.CUTOFF)
    km = KMeans(4, n_init=20, random_state=SEED).fit(S.scale(g1))
    seg = pd.Series(km.labels_, index=g1.index)
    rate = pd.Series(ytr, index=Xtr.index).groupby(seg.loc[Xtr.index]).mean()
    probs["Baseline: k-means segment"] = seg.loc[Xte.index].map(rate).values

    for name, gs in models().items():
        gs.fit(Xtr, ytr)
        fitted[name] = gs.best_estimator_
        probs[name] = gs.best_estimator_.predict_proba(Xte)[:, 1]
        rows.append({"model": name, "cv_auc": round(gs.best_score_, 3), "best_params": json.dumps(gs.best_params_)})
    cvres = pd.DataFrame(rows)

    test_rows = []
    for name, p in probs.items():
        auc = roc_auc_score(yte, p)
        lo, hi = bootstrap_auc(yte, p)
        # business view: flag the 20% of customers the model thinks are least likely to come back
        k = int(0.2 * len(p))
        flagged = np.argsort(p)[:k]
        caught = (yte[flagged] == 0).sum() / (yte == 0).sum()
        test_rows.append({"model": name, "test_auc": round(auc, 3), "auc_95ci_low": round(lo, 3), "auc_95ci_high": round(hi, 3),
                          "lapsers_caught_in_bottom_20pct": round(caught, 3),
                          "precision_bottom_20pct": round((yte[flagged] == 0).mean(), 3)})
    test = pd.DataFrame(test_rows).merge(cvres, on="model", how="left")
    test.to_csv(OUT / "ml_model_comparison.csv", index=False)
    print("\nmodel comparison (CV AUC on train, then test AUC with bootstrap 95% CI)")
    print(test.drop(columns="best_params").to_string(index=False))

    best = test[test["model"].isin(fitted)].sort_values("cv_auc", ascending=False).iloc[0]["model"]
    print(f"\nbest by cross-validation: {best}")

    # which features matter? permutation importance on the test set (how much AUC drops when a feature is shuffled)
    pi = permutation_importance(fitted[best], Xte, yte, scoring="roc_auc", n_repeats=20, random_state=SEED)
    imp = pd.DataFrame({"feature": FEATURES, "label": [NICE[f] for f in FEATURES], "auc_drop": pi.importances_mean,
                        "sd": pi.importances_std}).sort_values("auc_drop", ascending=False).round(4)
    imp.to_csv(OUT / "ml_feature_importance.csv", index=False)
    print("\npermutation importance (drop in test AUC)")
    print(imp.to_string(index=False))

    # a small tree to read as rules (depth 3), fitted on the training set
    small = DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=SEED).fit(Xtr, ytr)
    rules = export_text(small, feature_names=[NICE[f] + " (log)" if f not in ("orders_per_month", "is_uk") else NICE[f]
                                              for f in FEATURES])
    (OUT / "ml_tree_rules.txt").write_text(rules)
    small_auc = roc_auc_score(yte, small.predict_proba(Xte)[:, 1])
    print(f"\ndepth-3 tree for explaining: test AUC {small_auc:.3f}")

    # score everyone at the end of the data with the best model, refit on all year 1 customers
    final = models()[best].fit(X, y).best_estimator_
    snap = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    Xn = features(df, raw, snap - pd.DateOffset(years=1), snap)
    risk = pd.DataFrame({"CustomerID": Xn.index, "p_order_next_year": final.predict_proba(prep(Xn[FEATURES]))[:, 1]})
    risk["p_order_next_year"] = risk["p_order_next_year"].round(3)
    risk.to_csv(OUT / "ml_next_year_scores.csv", index=False)
    print(f"\nscored {len(risk):,} customers active in the last 12 months (snapshot {snap:%d %b %Y})")

    summary = {"customers": int(len(X)), "came_back_rate": round(float(y.mean()), 3), "train": int(len(Xtr)),
               "test": int(len(Xte)), "best_model": best, "small_tree_test_auc": round(small_auc, 3)}
    (OUT / "ml_summary.json").write_text(json.dumps(summary, indent=2))
    charts(yte, probs, imp, small, best)
    print("\ncharts saved to results/charts")


def charts(yte, probs, imp, small, best):
    fig, ax = plt.subplots(figsize=(6.2, 5))
    cols = {"Baseline: recency only": "#bbbbbb", "Baseline: k-means segment": "#8c8c8c", "Logistic regression": "#1b6ca8",
            "Decision tree": "#3a9d5d", "Random forest": "#e07b39", "Gradient boosting": "#7d5ba6"}
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, color=cols[name], lw=2 if name == best else 1.2, label=f"{name} ({roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#ccc", lw=1)
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curves on the test set (AUC in brackets)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS / "ml_roc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    d = imp.iloc[::-1]
    ax.barh(d["label"], d["auc_drop"], xerr=d["sd"], color="#1b6ca8")
    ax.set(xlabel="drop in test AUC when the feature is shuffled", title=f"What drives the prediction ({best})")
    fig.tight_layout()
    fig.savefig(CHARTS / "ml_feature_importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    plot_tree(small, feature_names=[NICE[f] for f in FEATURES], class_names=["no", "yes"], filled=True,
              impurity=False, proportion=True, rounded=True, fontsize=7, ax=ax)
    ax.set_title("Depth-3 decision tree: will the customer order again next year? (log features)", fontsize=10)
    fig.tight_layout()
    fig.savefig(CHARTS / "ml_decision_tree.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
