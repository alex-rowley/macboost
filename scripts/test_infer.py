"""Bit-identity of the compiled scorer against the numpy traversal.

Scores the committed fixture models (scripts/fixtures, made by
make_infer_fixtures.py) and thousands of random synthetic forests through
PyModel(backend="c") and PyModel(backend="numpy") and asserts the float32
output bytes are identical. Runs anywhere the compiled library loads: the
Linux CI job installs the manylinux wheel; on a Mac build it with
    cc -O2 -std=c99 -shared -fPIC -o /tmp/libmacboost_infer.dylib python/macboost/_infer.c
and point MACBOOST_INFER_LIB at it.
"""

import json
import os
import pickle
import sys
from pathlib import Path

os.environ["MACBOOST_FORCE_PYTHON"] = "1"          # estimators use PyModel, not Metal
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np  # noqa: E402

from macboost import MacBoostClassifier, MacBoostRegressor  # noqa: E402
from macboost._pyinfer import PyModel, c_scorer_available  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
rng = np.random.default_rng(int(os.environ.get("MACBOOST_INFER_TEST_SEED", "0")))
checks = 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)
    print(f"  ok: {msg}")


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def inputs(n, width, thresholds, cat_cols=(), data_bins=255):
    """Random rows with the awkward cases: NaN, +-inf, exact threshold ties,
    -0.0, and for categorical columns negatives, halves, huge, NaN."""
    X = rng.normal(size=(n, width)).astype(np.float32) * 3
    special = rng.random((n, width))
    X[special < 0.08] = np.nan
    X[(special >= 0.08) & (special < 0.10)] = np.inf
    X[(special >= 0.10) & (special < 0.12)] = -np.inf
    X[(special >= 0.12) & (special < 0.14)] = -0.0
    if thresholds.size:
        tie = (special >= 0.14) & (special < 0.30)
        X[tie] = rng.choice(thresholds, size=int(tie.sum()))
    for c in cat_cols:
        col = rng.integers(-3, data_bins + 5, n).astype(np.float32)
        kind = rng.random(n)
        col[kind < 0.1] += 0.5                     # rint ties
        col[(kind >= 0.1) & (kind < 0.15)] = 1e10
        col[(kind >= 0.15) & (kind < 0.2)] = np.nan
        col[(kind >= 0.2) & (kind < 0.22)] = -0.4
        X[:, c] = col
    return X


def compare(label, blob_or_path, X):
    c = PyModel(blob_or_path, backend="c")
    py = PyModel(blob_or_path, backend="numpy")
    check(c.backend == "c", f"{label}: compiled backend selected")
    rc, rp = c.predict_raw(X), py.predict_raw(X)
    check(same_bits(rc, rp), f"{label}: predict_raw bytes identical ({X.shape[0]} rows)")
    check(same_bits(c.predict(X), py.predict(X)), f"{label}: predict bytes identical")
    # Row order and chunking must not matter.
    check(same_bits(c.predict_raw(X[:1]), rp[:1]), f"{label}: single row identical")
    check(same_bits(c.predict_raw(np.asfortranarray(X)), rp),
          f"{label}: Fortran-ordered input identical")


check(c_scorer_available(), "compiled scorer library loads")

# --- committed fixtures (real trained models) ---------------------------------
for path in sorted(FIXTURES.glob("*.json")):
    m = json.load(open(path))
    thr = np.unique(np.concatenate([np.asarray(t["threshold"], np.float32)
                                    for t in m["trees"]]))
    cats = sorted({int(f) for t in m["trees"]
                   for f, fl in zip(t["feature"], t["flags"]) if f >= 0 and fl & 2})
    width = m["projection"]["inputWidth"] if m.get("projection") else m["numFeatures"]
    cat_cols = () if m.get("projection") else cats
    X = inputs(5000, width, thr, cat_cols, m["numBins"] - 1)
    compare(path.stem, path, X)

    # Estimator-level API: load_model and pickle both land on the compiled path.
    cls = MacBoostClassifier if m["objective"] in (1, 2) or m.get("numClasses", 1) > 1 \
        else MacBoostRegressor
    est = cls.load_model(path)
    check(est.inference_backend == "c", f"{path.stem}: estimator reports backend 'c'")
    ref = PyModel(path, backend="numpy").predict_raw(X)
    check(same_bits(est._raw_predict(X), ref), f"{path.stem}: estimator predictions identical")
    est2 = pickle.loads(pickle.dumps(est))
    check(est2.inference_backend == "c" and same_bits(est2._raw_predict(X), ref),
          f"{path.stem}: pickle round trip stays on 'c' and identical")

# --- random synthetic forests ----------------------------------------------------
def synthetic(T, F, num_bins, K, cat_cols, max_depth):
    """A model dict with random heap trees of varying depth, random default
    directions, random category masks and leaf values spanning 1e-9..1e3."""
    data_bins = num_bins - 1
    trees = []
    for t in range(T):
        d = int(rng.integers(0, max_depth + 1))
        size = (1 << (d + 1)) - 1
        internal = (1 << d) - 1
        feature = np.full(size, -1, np.int64)
        threshold = np.zeros(size, np.float32)
        flags = np.zeros(size, np.uint8)
        mask = np.zeros((size, 8), np.uint64)
        for i in range(internal):
            parent = (i - 1) // 2
            if i > 0 and feature[parent] < 0:
                continue                           # child of a leaf stays a leaf
            if rng.random() < 0.15:
                continue                           # early leaf
            f = int(rng.integers(0, F))
            feature[i] = f
            if f in cat_cols:
                flags[i] = 2 | int(rng.integers(0, 2))
                words = rng.integers(0, 1 << 32, 8, dtype=np.uint64)
                mask[i] = words
            else:
                flags[i] = int(rng.integers(0, 2))
                r = rng.random()
                threshold[i] = (np.float32(rng.normal() * 3) if r < 0.9
                                else np.float32(-0.0) if r < 0.93
                                else np.float32(np.inf) if r < 0.96
                                else np.float32(np.nan))
        mag = 10.0 ** rng.uniform(-9, 3, size)
        leaf = (rng.choice([-1, 1], size) * mag).astype(np.float32)
        leaf[rng.random(size) < 0.05] = 0.0
        leaf[rng.random(size) < 0.02] = -0.0
        tree = {"feature": feature.tolist(), "threshold": threshold.tolist(),
                "leaf": leaf.tolist(), "flags": flags.tolist()}
        if cat_cols and rng.random() < 0.8:
            tree["catMask"] = mask.ravel().tolist()
        trees.append(tree)
    base = rng.normal(size=K).astype(np.float32).tolist()
    return {"version": 1, "objective": 5 if rng.random() < 0.2 else 0,
            "numBins": num_bins, "numFeatures": F, "numClasses": K,
            "baseScore": base[0], "baseScores": base, "trees": trees}


trials = int(os.environ.get("MACBOOST_INFER_TEST_TRIALS", "300"))
for trial in range(trials):
    K = int(rng.choice([1, 1, 1, 3, 5]))
    T = int(rng.integers(1, 48)) * K if trial < trials - 1 else 3000
    F = int(rng.integers(1, 24))
    num_bins = int(rng.choice([16, 64, 256]))
    cat_cols = set(int(c) for c in rng.choice(F, size=min(F, int(rng.integers(0, 4))), replace=False))
    model = synthetic(T, F, num_bins, K, cat_cols, max_depth=2 if T == 3000 else 7)
    # json allows NaN/inf tokens (Python's json emits them; the loader reads them)
    blob = json.dumps(model).encode()
    thr = np.unique(np.concatenate([np.asarray(t["threshold"], np.float32) for t in model["trees"]]))
    X = inputs(int(rng.integers(0, 400)), F, thr[np.isfinite(thr)], sorted(cat_cols), num_bins - 1)
    c = PyModel(blob, backend="c")
    py = PyModel(blob, backend="numpy")
    if not same_bits(c.predict_raw(X), py.predict_raw(X)):
        print(f"FAIL: synthetic trial {trial}: T={T} F={F} K={K} bins={num_bins} cats={sorted(cat_cols)}")
        sys.exit(1)
    checks += 1
print(f"  ok: {trials} random synthetic forests identical (up to 3000 trees, 5 classes, 3 bin counts)")

print(f"\nCompiled-scorer bit-identity tests PASSED ({checks} checks)")
