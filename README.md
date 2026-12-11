# Customer Segmentation and Repurchase Prediction

I wanted to see if I could split a company's customers into a few groups that actually mean something, check if those groups predict what customers do next, and then see if a machine learning model can predict who will order again better than the groups can. I used two years of real transactions from a UK online gift wholesaler.

**Dashboard:** open `index.html` (live link in the About section, GitHub Pages). It's one file with everything inside, so it also works offline. You can look up any customer, see their predicted chance of ordering next year, filter by segment and copy a segment's customer list as CSV.

## Main findings

- **19% of customers (Champions) bring in 72% of the revenue.** That's 1,110 customers out of 5,852.
- **At-risk regulars** (25% of customers, 19% of revenue) have ordered a median of 5 times, but their last order was a median of 157 days ago. They're the group most worth winning back.
- The segments held up a year later. I built them on year 1 only, and in year 2 **96% of Champions ordered again vs 40% of Lapsed**.
- **Machine learning beat the segments at predicting who orders again:** test AUC 0.80 vs 0.75 for the segments and 0.72 for recency alone. Of the 20% of customers the model flagged as least likely to return, 72% really didn't, about 2 times the base rate.

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning Repository (Chen, 2019): every transaction of a UK online retailer from 1 Dec 2009 to 9 Dec 2011, 1,067,371 rows. `segment.py` downloads it the first time you run it, from the copy inside the [onlineretail2](https://github.com/allanvc/onlineretail2) R package on GitHub (same rows, pinned to one commit), because the UCI site needs a browser download.

Cleaning: I removed exact duplicate rows, rows with no customer ID, cancellations and bad-debt adjustments, zero or negative quantity or price, and non-product codes (postage, fees, adjustments, vouchers). That leaves 776,582 rows, 5,852 customers and GBP 17.07M of revenue. Every step and its row count is in `results/data_quality.csv` after you run it.

## Part 1: segmentation (`segment.py`)

1. **RFM** for each customer: recency (days since the last order), frequency (number of orders) and monetary (total spend). These are very skewed (18 customers spent over 100 times the median), so I logged and standardised them.
2. **Build on year 1, check on year 2.** I built the segments on Dec 2009 to Nov 2010 only (4,239 customers), then looked at what each group did from Dec 2010 to Nov 2011.
3. **k-means, k = 2 to 8.** k = 2 has the best silhouette, but it just splits active vs inactive customers. From k = 3 up, **k = 4 had the best silhouette (0.340) and Davies-Bouldin (0.975)**.
4. **Stability:** across 20 bootstrap refits, the mean adjusted Rand index was 0.93.
5. **Final list:** I reran it on all two years for the business.

| segment | customers | share of revenue | median days since last order | median orders | what to do |
|---|---|---|---|---|---|
| Champions | 1,110 (19%) | 72% | 15 | 13 | protect: account manager, early access, volume pricing |
| At-risk regulars | 1,468 (25%) | 19% | 157 | 5 | re-engage now with reorder reminders and a targeted offer |
| New or occasional | 1,220 (21%) | 6% | 23 | 3 | convert: reason to order again soon, cross-sell |
| Lapsed | 2,054 (35%) | 4% | 398 | 1 | one win-back offer to the higher spenders, then stop spending |

| year 1 segment | ordered again in year 2 | avg year 2 spend (GBP) |
|---|---|---|
| Champions | 96% | 6,229 |
| At-risk regulars | 74% | 1,151 |
| New or occasional | 66% | 613 |
| Lapsed | 40% | 290 |

I also tried the classic shortcut: score R, F and M from 1 to 5 by quintile and add them up. It explained slightly more of year 2 spending than k-means (eta squared 0.294 vs 0.283), so k-means didn't predict better. What it gave me was groups that come from the data and are easy to describe.

## Part 2: who will order again? (`predict.py`)

- **Target:** did a year 1 customer place any order in year 2? 63.9% did.
- **Features (year 1 only):** days since last order, orders, spend, days since first order, average order value, different products bought, months with an order, orders per month, cancelled orders, and UK or not.
- **Split:** 75% train (3,179) and 25% test (1,060), stratified. The test set is only used once, at the end.
- **Models:** each tuned with 5-fold cross-validation on the training set. 95% confidence intervals come from 1,000 bootstrap resamples of the test set.

| model | test AUC | 95% CI | lapsers caught in the 20% flagged as least likely to return |
|---|---|---|---|
| Baseline: recency only | 0.721 | 0.688 - 0.750 | 37% |
| Baseline: k-means segment | 0.751 | 0.723 - 0.778 | 36% |
| Logistic regression | 0.795 | 0.769 - 0.821 | 39% |
| Decision tree | 0.781 | 0.752 - 0.809 | 39% |
| Random forest | 0.800 | 0.773 - 0.827 | 39% |
| Gradient boosting (picked by CV) | 0.798 | 0.771 - 0.824 | 40% |

- All four models beat both baselines. They're within about 0.02 AUC of each other and their intervals overlap, so plain logistic regression is almost as good.
- **Permutation importance:** days since last order matters most (shuffling it drops the AUC by 0.074), then spend (0.029) and number of orders (0.018).
- I refit the chosen model on all year 1 customers and scored the 4,261 customers active in the last 12 months. The average predicted chance of ordering again is 0.89 for Champions, 0.57 for At-risk regulars and 0.37 for Lapsed.

## Limitations

- Only a few features, and revenue rather than profit.
- One UK retailer from 2009 to 2011, and only one year 1 to year 2 split.
- Next I'd predict spend as well (a customer lifetime value model) and test on a later period.

## Run it

Python 3.13.

```
pip install -r requirements.txt
python segment.py    # downloads the data the first time, then segments (about 15 s)
python predict.py    # machine learning comparison and scoring (about 1 min)
```

Results and charts go to `results/`.

## Files

```
segment.py        data download, cleaning, RFM, k-means, year 2 check, charts
predict.py        machine learning model comparison and scoring
index.html        the dashboard (GitHub Pages serves this)
requirements.txt  package versions
README.md         this file
```

## Data and license

Online Retail II by Daqing Chen, UCI Machine Learning Repository, CC BY 4.0 (doi: 10.24432/C5CG6D). The dashboard uses Chart.js (MIT).
