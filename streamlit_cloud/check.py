import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import joblib
import pandas as pd
from schema import EXAMPLES

models = joblib.load(Path(__file__).with_name("model.pkl"))
orders = list(EXAMPLES.values())
scores = models["order"].predict(pd.DataFrame(orders))
assert all(1 <= s <= 5 for s in scores)


def predict(times):
    rows = [dict(orders[1], transit_days=d, days_late=l) for d, l in times]
    return models["delivery"].predict(pd.DataFrame(rows)).clip(1, 5)


low, average, good, high = predict([(40, 25), (23, 2), (16, 0), (3, -10)])
assert low < 2.5 <= average < 3.5 <= good < 4.1 <= high
for values in (predict([(30, i) for i in range(-10, 26)]),
               predict([(i, 0) for i in range(1, 51)])):
    assert all(a >= b for a, b in zip(values, values[1:]))
print("Checks passed", low, average, good, high)
