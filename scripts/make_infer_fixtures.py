"""Train the small models that scripts/test_infer.py scores through both the
numpy and the compiled traversal. Needs the Metal core (Apple silicon); the
fixtures are committed so the Linux CI job can run without it.

    PYTHONPATH=python python scripts/make_infer_fixtures.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from macboost import MacBoostClassifier, MacBoostRegressor, Projection  # noqa: E402

OUT = Path(__file__).resolve().parent / "fixtures"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)
N = 20_000


def numeric(n, cols, nan_cols=(), nan_rate=0.3):
    X = rng.normal(size=(n, cols)).astype(np.float32)
    for c in nan_cols:
        X[rng.random(n) < nan_rate, c] = np.nan
    return X


# Regression on numerics with missing values: learned default directions.
X = numeric(N, 8, nan_cols=(0, 3, 5))
y = np.nan_to_num(X[:, 0]) * 2 + X[:, 1] ** 2 + np.where(np.isnan(X[:, 3]), 1.5, 0)
MacBoostRegressor(n_estimators=30, max_depth=5).fit(X, y) \
    .save_model(OUT / "regression_nan.json")

# Categoricals of two cardinalities, with missing category values, grown leaf-wise.
Xc = np.hstack([numeric(N, 4), rng.integers(0, 40, (N, 1)), rng.integers(0, 200, (N, 1))]) \
    .astype(np.float32)
Xc[rng.random(N) < 0.1, 5] = np.nan
eff40, eff200 = rng.normal(size=40), rng.normal(size=200)
yc = Xc[:, 0] + eff40[Xc[:, 4].astype(int)] \
    + np.where(np.isnan(Xc[:, 5]), 0.7, eff200[np.nan_to_num(Xc[:, 5]).astype(int)])
MacBoostRegressor(n_estimators=25, num_leaves=15, max_depth=8, categorical_features=[4, 5]) \
    .fit(Xc, yc).save_model(OUT / "categorical.json")

# Binary classifier with missing values.
yb = (y > np.median(y)).astype(np.float32)
MacBoostClassifier(n_estimators=20, max_depth=4).fit(X, yb) \
    .save_model(OUT / "binary.json")

# Three classes with a categorical column: tree t scores class t % 3.
ym = np.digitize(yc, np.quantile(yc, [0.33, 0.66])).astype(np.float32)
MacBoostClassifier(n_estimators=10, max_depth=4, categorical_features=[4]) \
    .fit(Xc, ym).save_model(OUT / "multiclass.json")

# Stored projection: a PCA block on the first 8 columns, 4 passthrough
# columns, and a NaN fill on one passthrough column.
Xp = numeric(N, 12, nan_cols=(9,), nan_rate=0.2)
comps = np.linalg.qr(rng.normal(size=(8, 8)))[0][:3].astype(np.float32)
proj = Projection.from_pca(comps, Xp[:, :8].mean(axis=0), input_width=12,
                           passthrough=[8, 9, 10, 11])
proj.fill = np.array([np.nan] * 9 + [0.0, np.nan, np.nan], dtype=np.float32)
scores = (Xp[:, :8] - Xp[:, :8].mean(axis=0)) @ comps.T
yp = scores[:, 0] + 0.5 * scores[:, 1] * Xp[:, 8] + np.nan_to_num(Xp[:, 9])
MacBoostRegressor(n_estimators=20, max_depth=4, projection=proj).fit(Xp, yp) \
    .save_model(OUT / "projection.json")

# Poisson: exp link in predict().
ypo = rng.poisson(np.exp(0.3 * np.nan_to_num(X[:, 1]))).astype(np.float32)
MacBoostRegressor(n_estimators=20, max_depth=4, objective="poisson").fit(X, ypo) \
    .save_model(OUT / "poisson.json")

for f in sorted(OUT.glob("*.json")):
    print(f"{f.name:22s} {f.stat().st_size / 1024:7.1f} KB")
