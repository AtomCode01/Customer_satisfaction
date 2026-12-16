"""Run from any directory with the repository CSV in data/."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from schema import FIELDS, TIMING

ROOT = Path(__file__).resolve().parent


def prepare():
    df = pd.read_csv(ROOT.parent / "data/olist_customers_dataset.csv", low_memory=False)
    df = df.drop_duplicates("order_id").copy()
    def day(name):
        return pd.to_datetime(df[name], errors="coerce").dt.normalize()
    arrival = day("order_delivered_customer_date")
    df["transit_days"] = (arrival - day("order_purchase_timestamp")).dt.days
    df["days_late"] = (arrival - day("order_estimated_delivery_date")).dt.days
    return df[df.review_score.isin(range(1, 6)) & df.transit_days.ge(0)
              & df.days_late.le(df.transit_days)].dropna(subset=list(FIELDS)+["customer_unique_id"])


def train():
    df = prepare()
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    fit, test = next(split.split(df, groups=df.customer_unique_id))
    y = df.review_score
    counts = y.iloc[fit].value_counts()
    models = {}
    report = dict(train=len(fit), test=len(test), ratings=y.value_counts().sort_index().to_dict())
    for mode, extra in [("order", []), ("delivery", TIMING)]:
        x = df[list(FIELDS) + extra]
        for power in (0, .45):
            weights = y.iloc[fit].map((len(fit) / (5 * counts)) ** power)
            model = HistGradientBoostingRegressor(
                max_iter=85, max_leaf_nodes=12, min_samples_leaf=100,
                learning_rate=.08, early_stopping=False, random_state=42,
                monotonic_cst=[0]*len(FIELDS) + [-1]*len(extra))
            model.fit(x.iloc[fit], y.iloc[fit], sample_weight=weights)
            actual = y.iloc[test]
            pred = model.predict(x.iloc[test]).clip(1, 5)
            errors = (actual - pred).abs()
            by_star = errors.groupby(actual).mean()
            report[mode + ("_balanced" if power else "_baseline")] = dict(
                mae=round(errors.mean(), 3), macro=round(by_star.mean(), 3),
                per_star=by_star.round(3).to_dict())
            if power:
                models[mode] = model
    joblib.dump(models, ROOT / "model.pkl", compress=3)
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    train()
