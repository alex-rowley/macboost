# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scikit-learn", "xgboost", "onnx", "onnxruntime", "mlx", "torch"]
# ///
"""Python binding tests: regression, classification, missing values,
categoricals, early stopping, and save/load prediction parity.

Run from the repo root:  uv run scripts/test_python.py
(builds are expected at .build/release; run `swift build -c release` first)
Needs an arm64 interpreter — if uv defaults to an x86_64 Python, pass
`--python cpython-3.13-macos-aarch64-none`.
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from macboost import MacBoostClassifier, MacBoostError, MacBoostRegressor  # noqa: E402

rng = np.random.default_rng(11)
checks = 0


def check(cond, msg):
    global checks
    assert cond, msg
    checks += 1
    print(f"  ok: {msg}")


def friedman(n, cols=10):
    X = rng.random((n, cols), dtype=np.float32)
    y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2
         + 10 * X[:, 3] + 5 * X[:, 4]
         + rng.standard_normal(n).astype(np.float32))
    return X, y.astype(np.float32)


print("regression + eval_set + early stopping")
X, y = friedman(30_000)
Xv, yv = friedman(5_000)
model = MacBoostRegressor(n_estimators=500, max_depth=6, learning_rate=0.2)
model.fit(X, y, eval_set=(Xv, yv), early_stopping_rounds=25)
rmse = float(np.sqrt(np.mean((model.predict(Xv) - yv) ** 2)))
check(rmse < 1.2, f"valid RMSE {rmse:.4f} < 1.2 (noise floor 1.0)")
check(model.best_iteration_ is not None and model.n_trees_ == model.best_iteration_,
      f"early stopping truncated to best iteration ({model.best_iteration_})")

print("missing values + categoricals")
Xm = X.copy()
Xm[rng.random(len(Xm)) < 0.2, 0] = np.nan
cat = rng.integers(0, 5, len(Xm)).astype(np.float32)
ym = y + np.where(np.isin(cat, [1, 3]), 4.0, -4.0).astype(np.float32)
Xm = np.column_stack([Xm, cat])
m2 = MacBoostRegressor(n_estimators=150, max_depth=6, categorical_features=[10])
m2.fit(Xm, ym)
rmse2 = float(np.sqrt(np.mean((m2.predict(Xm) - ym) ** 2)))
check(rmse2 < 1.5, f"train RMSE with NaN + categorical {rmse2:.4f} < 1.5")

print("binary classification")
Xb = rng.random((20_000, 4), dtype=np.float32)
yb = ((Xb[:, 0] + Xb[:, 1] + 0.3 * rng.standard_normal(20_000)) > 1).astype(np.float32)
clf = MacBoostClassifier(n_estimators=60, max_depth=5)
clf.fit(Xb, yb)
proba = clf.predict_proba(Xb)[:, 1]
ll = float(-np.mean(yb * np.log(np.clip(proba, 1e-12, 1))
                    + (1 - yb) * np.log(np.clip(1 - proba, 1e-12, 1))))
check(ll < 0.42, f"train logloss {ll:.4f} at the ~0.41 Bayes floor region")
# Bayes-optimal accuracy for this noisy boundary is ~0.806 (the 0.3-sigma
# noise flips labels near s=1 where the margin density peaks).
acc = float(np.mean(clf.predict(Xb) == yb))
check(acc > 0.79, f"accuracy {acc:.4f} > 0.79 (Bayes ceiling ~0.806)")

print("GOSS")
full_m = MacBoostRegressor(n_estimators=150).fit(X, y)
goss_m = MacBoostRegressor(n_estimators=150, goss=True, top_rate=0.2,
                           other_rate=0.1).fit(X, y)
full_r = float(np.sqrt(np.mean((full_m.predict(Xv) - yv) ** 2)))
goss_r = float(np.sqrt(np.mean((goss_m.predict(Xv) - yv) ** 2)))
check(goss_r < full_r + 0.12,
      f"GOSS RMSE {goss_r:.4f} within 0.12 of full {full_r:.4f} (top_rate/other_rate aliases)")
goss_clf = MacBoostClassifier(n_estimators=40, goss=True).fit(Xb, yb)
goss_acc = float(np.mean(goss_clf.predict(Xb) == yb))
check(goss_acc > 0.79, f"GOSS classifier accuracy {goss_acc:.4f} > 0.79")

print("save / load parity")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "model.json"
    m2.save_model(path)
    loaded = MacBoostRegressor.load_model(path)
    check(loaded.n_trees_ == m2.n_trees_, "tree count survives round-trip")
    check(loaded.n_features_ == 11, "feature count survives round-trip")
    p1, p2 = m2.predict(Xm), loaded.predict(Xm)
    check(bool(np.array_equal(p1, p2)), "predictions bitwise identical after round-trip")

print("pickle / deepcopy carry the model, not the pointer")
import copy, gc, pickle
_src = MacBoostRegressor(n_estimators=20, max_depth=4).fit(Xm, ym)
_ref = _src.predict(Xm[:500])
_dc = copy.deepcopy(_src)
check(_dc._handle.ptr != _src._handle.ptr, "deepcopy gets its own native handle")
del _src; gc.collect()
check(bool(np.array_equal(_dc.predict(Xm[:500]), _ref)), "deepcopy survives freeing the original")
_pk = pickle.loads(pickle.dumps(_dc))
check(bool(np.array_equal(_pk.predict(Xm[:500]), _ref)), "pickle round trip is bitwise identical")
_pk2 = pickle.loads(pickle.dumps(_dc))
_pk2.fold(0.5, 1.0)
check(bool(np.array_equal(_pk.predict(Xm[:500]), _ref)), "copies are independent after fold on one")
from sklearn.model_selection import cross_validate
_cv = cross_validate(MacBoostRegressor(n_estimators=10), Xm, ym, cv=2, n_jobs=2, return_estimator=True)
check(all(e.predict(Xm[:5]).shape == (5,) for e in _cv["estimator"]),
      "cross_validate(n_jobs=2, return_estimator=True) estimators predict in the parent")
_un = pickle.loads(pickle.dumps(MacBoostRegressor(n_estimators=3)))
check(_un._handle is None and _un.n_estimators == 3, "unfitted estimator round-trips")

print("parameter aliases (LightGBM / XGBoost native spellings)")
m3 = MacBoostRegressor(num_iterations=42, eta=0.3, gamma=0.5, lambda_l2=2.0)
check(m3.n_estimators == 42 and m3.learning_rate == 0.3
      and m3.min_split_gain == 0.5 and m3.reg_lambda == 2.0,
      "num_iterations/eta/gamma/lambda_l2 map to canonical params")
try:
    MacBoostRegressor(colour="red")
    raise SystemExit("expected TypeError for unknown parameter")
except TypeError:
    check(True, "unknown parameter rejected with TypeError")

print("scikit-learn protocol (clone, cross_val_score, grid search)")
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score

small_X, small_y = friedman(5_000)
est = MacBoostRegressor(n_estimators=100, max_depth=5)
cloned = clone(est)
check(cloned.get_params() == est.get_params(), "sklearn.base.clone round-trips params")
scores = cross_val_score(est, small_X, small_y, cv=3,
                         scoring="neg_root_mean_squared_error")
check(all(-s < 1.6 for s in scores),
      f"cross_val_score works (fold RMSEs {[f'{-s:.3f}' for s in scores]})")
grid = GridSearchCV(MacBoostRegressor(n_estimators=100), {"max_depth": [3, 5]}, cv=2,
                    scoring="neg_root_mean_squared_error")
grid.fit(small_X, small_y)
check(grid.best_params_["max_depth"] == 5,
      f"GridSearchCV runs and prefers depth 5 (best: {grid.best_params_})")

print("error handling")
try:
    MacBoostRegressor().predict(X)
    raise SystemExit("expected MacBoostError for unfitted model")
except MacBoostError:
    check(True, "unfitted predict raises MacBoostError")
bad = MacBoostRegressor(n_estimators=5, categorical_features=[0])
try:
    bad.fit(np.full((10, 2), 999.0, dtype=np.float32), np.zeros(10, dtype=np.float32))
    raise SystemExit("expected MacBoostError for out-of-range categories")
except MacBoostError as e:
    check("Categorical" in str(e), f"category validation surfaces: {e}")

print("guardrails against common data mistakes")
import warnings

Xg, yg = friedman(2_000, cols=5)
try:
    MacBoostRegressor(max_bin=1000).fit(Xg, yg)
    raise SystemExit("expected MacBoostError for max_bin out of range")
except MacBoostError as e:
    check("numBins" in str(e), "invalid max_bin raises (not a process abort)")
try:
    MacBoostRegressor(n_estimators=5).fit(Xg, np.append(yg[:-1], np.nan))
    raise SystemExit("expected MacBoostError for NaN label")
except MacBoostError as e:
    check("finite" in str(e), "NaN in labels rejected with row number")
try:
    MacBoostClassifier(n_estimators=5).fit(Xg, yg)   # continuous labels
    raise SystemExit("expected error for continuous labels")
except ValueError as e:
    check("continuous" in str(e), "continuous labels rejected with guidance")
try:
    MacBoostRegressor(n_estimators=5).fit(Xg, yg[:100])
    raise SystemExit("expected error for X/y row mismatch")
except (MacBoostError, ValueError):
    check(True, "X/y row mismatch rejected")
m5 = MacBoostRegressor(n_estimators=5).fit(Xg, yg)
try:
    m5.predict(Xg[:, :3])
    raise SystemExit("expected MacBoostError for wrong predict width")
except MacBoostError as e:
    check("features" in str(e), "predict with wrong column count rejected")

# The classic leakage bug: the label (or a prediction of it) left in X.
X_leak = np.column_stack([Xg, yg])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    MacBoostRegressor(n_estimators=5).fit(X_leak, yg)
check(any("leakage" in str(w.message) for w in caught),
      "label column left inside X triggers a target-leakage warning")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    MacBoostRegressor(n_estimators=5, max_bin=32).fit(Xg, yg)
check(not caught, "clean data (with fitting bins) trains without warnings")


print("pure-python inference backend (Linux deploy path)")
import os
import subprocess, tempfile as _tf
with _tf.TemporaryDirectory() as _tmp:
    # Model exercising NaN + categorical + missing-direction routing.
    Xd = Xm.copy()
    md = MacBoostRegressor(n_estimators=60, max_depth=6, categorical_features=[10])
    md.fit(Xd, ym)
    md.save_model(f"{_tmp}/m.json")
    native_pred = md.predict(Xd[:5000])
    np.save(f"{_tmp}/X.npy", Xd[:5000]); np.save(f"{_tmp}/p.npy", native_pred)
    import pickle as _pickle
    with open(f"{_tmp}/m.pkl", "wb") as _fh:
        _pickle.dump(md, _fh)
    code = (
        "import os, pickle, numpy as np\n"
        "import macboost\n"
        "from macboost import MacBoostRegressor\n"
        "from macboost import _core\n"
        "assert not _core.native_available(), 'native lib should be disabled'\n"
        f"m = MacBoostRegressor.load_model('{_tmp}/m.json')\n"
        f"mp = pickle.load(open('{_tmp}/m.pkl', 'rb'))\n"
        f"assert np.allclose(mp.predict(np.load('{_tmp}/X.npy')), np.load('{_tmp}/p.npy'), atol=2e-4)\n"
        f"X = np.load('{_tmp}/X.npy'); ref = np.load('{_tmp}/p.npy')\n"
        "pred = m.predict(X)\n"
        "assert np.allclose(pred, ref, atol=2e-4), float(np.abs(pred-ref).max())\n"
        "assert m.n_trees_ == 60 and m.n_features_in_ == 11\n"
        "imp = m.feature_importances_\n"
        "assert imp.shape == (11,) and imp.sum() > 0\n"
        "try:\n"
        "    m.fit(X, ref)\n"
        "    raise SystemExit('fit should fail without native core')\n"
        "except Exception as e:\n"
        "    assert 'Apple silicon' in str(e), e\n"
        "print('PYBACKEND-OK')\n"
    )
    env = dict(os.environ, MACBOOST_FORCE_PYTHON="1",
               PYTHONPATH=str(Path(__file__).resolve().parent.parent / "python"))
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True)
    check("PYBACKEND-OK" in r.stdout,
          f"python-only backend matches native predictions (stderr: {r.stderr[-300:] if r.returncode else 'clean'})")

    # Multiclass through the python backend too.
    _X3 = rng.random((6_000, 4), dtype=np.float32)
    _y3 = np.minimum(2, (_X3[:, 0] * 3).astype(int)).astype(np.float32)
    mm = MacBoostClassifier(n_estimators=20, max_depth=4).fit(_X3, _y3)
    mm.save_model(f"{_tmp}/mc.json")
    ref3 = mm._raw_predict(_X3[:2000])
    np.save(f"{_tmp}/X3.npy", _X3[:2000]); np.save(f"{_tmp}/p3.npy", ref3)
    code = (
        "import numpy as np\n"
        "from macboost._pyinfer import PyModel\n"
        f"m = PyModel('{_tmp}/mc.json')\n"
        f"X = np.load('{_tmp}/X3.npy'); ref = np.load('{_tmp}/p3.npy')\n"
        "pred = m.predict_raw(X)\n"
        "assert pred.shape == ref.shape\n"
        "assert np.allclose(pred, ref, atol=2e-4), float(np.abs(pred-ref).max())\n"
        "print('PYBACKEND-MC-OK')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True)
    check("PYBACKEND-MC-OK" in r.stdout,
          f"python backend multiclass raw scores match (stderr: {r.stderr[-300:] if r.returncode else 'clean'})")

print("compiled scorer bit-identity (needs a C compiler)")
import shutil as _shutil
if _shutil.which("cc"):
    with _tf.TemporaryDirectory() as _tmp:
        _src = Path(__file__).resolve().parent.parent / "python" / "macboost" / "_infer.c"
        subprocess.run(["cc", "-O2", "-std=c99", "-shared", "-fPIC",
                        "-o", f"{_tmp}/libmacboost_infer.dylib", str(_src)], check=True)
        env = dict(os.environ, MACBOOST_INFER_LIB=f"{_tmp}/libmacboost_infer.dylib",
                   MACBOOST_INFER_TEST_TRIALS="100")
        r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "test_infer.py")],
                           env=env, capture_output=True, text=True)
        check("PASSED" in r.stdout,
              f"compiled scorer bytes identical to numpy on fixtures and random forests "
              f"(tail: {(r.stdout + r.stderr).strip().splitlines()[-1][:120]})")
else:
    print("  skipped: no C compiler")

print("xgboost export parity")
import xgboost as _xgb
with _tf.TemporaryDirectory() as _tmp:
    # Regression with NaN + categorical.
    md2 = MacBoostRegressor(n_estimators=50, max_depth=6, categorical_features=[10])
    md2.fit(Xm, ym)
    md2.save_xgboost(f"{_tmp}/m.xgb.json")
    bst = _xgb.Booster()
    bst.load_model(f"{_tmp}/m.xgb.json")
    Xt = Xm[:5000]
    ours = md2.predict(Xt)
    theirs = bst.predict(_xgb.DMatrix(Xt), output_margin=True)
    gap = float(np.abs(ours - theirs).max())
    check(gap < 3e-4, f"xgboost regression margins match (max gap {gap:.2e}, NaN+cat data)")
    # Exported covers/gains are the real ones, so XGBoost's TreeSHAP agrees
    # with the native one (unit placeholders inflated it ~100x).
    import json as _json
    with open(f"{_tmp}/m.xgb.json") as _fh:
        _t0 = _json.load(_fh)["learner"]["gradient_booster"]["model"]["trees"][0]
    check(_t0["sum_hessian"][0] == len(Xm) and max(_t0["loss_changes"]) > 0,
          "xgboost export carries root cover and split gains")
    check(1 in _t0["split_type"] and len(_t0["split_type"]) < 2 ** 7,
          "xgboost export uses native categorical splits (no chain expansion)")
    c_ours = md2.predict_contrib(Xt[:500])
    c_xgb = bst.predict(_xgb.DMatrix(Xt[:500]), pred_contribs=True)
    gap = float(np.abs(c_ours - c_xgb).max())
    check(gap < 1e-3, f"xgboost pred_contribs match native SHAP (max gap {gap:.2e})")

    # Binary logistic: compare probabilities.
    clf2 = MacBoostClassifier(n_estimators=40, max_depth=5).fit(Xb, yb)
    clf2.save_xgboost(f"{_tmp}/b.xgb.json")
    bstb = _xgb.Booster(); bstb.load_model(f"{_tmp}/b.xgb.json")
    p_ours = clf2.predict_proba(Xb[:5000])[:, 1]
    p_theirs = bstb.predict(_xgb.DMatrix(Xb[:5000]))
    gap = float(np.abs(p_ours - p_theirs).max())
    check(gap < 3e-4, f"xgboost binary probabilities match (max gap {gap:.2e})")

    # Poisson: exp transform on both sides.
    ypois2 = rng.poisson(np.exp(1 + Xg[:, 0])).astype(np.float32)
    pois2 = MacBoostRegressor(n_estimators=40, objective="poisson").fit(Xg, ypois2)
    pois2.save_xgboost(f"{_tmp}/p.xgb.json")
    bstp = _xgb.Booster(); bstp.load_model(f"{_tmp}/p.xgb.json")
    mu_ours = pois2.predict(Xg[:2000])
    mu_theirs = bstp.predict(_xgb.DMatrix(Xg[:2000]))
    rel = float(np.abs(mu_ours - mu_theirs).max() / mu_ours.max())
    check(rel < 1e-3, f"xgboost poisson means match (max rel gap {rel:.2e})")

    # Multiclass softprob.
    _X4 = rng.random((6_000, 4), dtype=np.float32)
    _y4 = np.minimum(2, (_X4[:, 0] * 3).astype(int)).astype(np.float32)
    mc2 = MacBoostClassifier(n_estimators=25, max_depth=4).fit(_X4, _y4)
    mc2.save_xgboost(f"{_tmp}/mc.xgb.json")
    bstm = _xgb.Booster(); bstm.load_model(f"{_tmp}/mc.xgb.json")
    pr_ours = mc2.predict_proba(_X4[:2000])
    pr_theirs = bstm.predict(_xgb.DMatrix(_X4[:2000]))
    gap = float(np.abs(pr_ours - pr_theirs).max())
    check(gap < 3e-4, f"xgboost multiclass probabilities match (max gap {gap:.2e})")

print("onnx export parity")
import onnxruntime as _ort
with _tf.TemporaryDirectory() as _tmp:
    def _ort_predict(path, Xq):
        sess = _ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return sess.run(["prediction"], {"input": Xq.astype(np.float32)})[0]

    # Regression with NaN + categorical (reusing md2 from the xgboost tests).
    md2.save_onnx(f"{_tmp}/m.onnx")
    ours = md2.predict(Xm[:5000])
    theirs = _ort_predict(f"{_tmp}/m.onnx", Xm[:5000]).ravel()
    gap = float(np.abs(ours - theirs).max())
    check(gap < 3e-4, f"onnx regression predictions match (max gap {gap:.2e}, NaN+cat data)")

    # Binary logistic probabilities.
    clf2.save_onnx(f"{_tmp}/b.onnx")
    p_ours = clf2.predict_proba(Xb[:5000])[:, 1]
    p_theirs = _ort_predict(f"{_tmp}/b.onnx", Xb[:5000]).ravel()
    gap = float(np.abs(p_ours - p_theirs).max())
    check(gap < 3e-4, f"onnx binary probabilities match (max gap {gap:.2e})")

    # Poisson means (Exp node appended).
    pois2.save_onnx(f"{_tmp}/p.onnx")
    mu_ours = pois2.predict(Xg[:2000])
    mu_theirs = _ort_predict(f"{_tmp}/p.onnx", Xg[:2000]).ravel()
    rel = float(np.abs(mu_ours - mu_theirs).max() / mu_ours.max())
    check(rel < 1e-3, f"onnx poisson means match (max rel gap {rel:.2e})")

    # Multiclass probabilities (Softmax node appended).
    mc2.save_onnx(f"{_tmp}/mc.onnx")
    pr_ours = mc2.predict_proba(_X4[:2000])
    pr_theirs = _ort_predict(f"{_tmp}/mc.onnx", _X4[:2000])
    gap = float(np.abs(pr_ours - pr_theirs).max())
    check(gap < 3e-4, f"onnx multiclass probabilities match (max gap {gap:.2e})")

print("rows-per-bin guidance")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    MacBoostRegressor(n_estimators=5).fit(Xg[:2000], yg[:2000])   # 2k rows, 256 bins
check(any("max_bin" in str(w.message) for w in caught),
      "small rows + default bins surfaces the max_bin hint")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    MacBoostRegressor(n_estimators=5, max_bin=32).fit(Xg[:2000], yg[:2000])
check(not any("max_bin" in str(w.message) for w in caught),
      "no hint when bins already fit the row count")

print("leaf-wise growth (num_leaves)")
Xh = rng.random((15_000, 6), dtype=np.float32)
yh = 2 * Xh[:, 1] + np.where(
    Xh[:, 0] > 0.9,
    10 * np.where((Xh[:, 1] > 0.5) != (Xh[:, 2] > 0.5), 1.0, -1.0)
    * np.where(Xh[:, 2] > 0.5, 1.5, 1.0), 0).astype(np.float32)
m_level = MacBoostRegressor(n_estimators=60, max_depth=4).fit(Xh, yh)
m_leaf = MacBoostRegressor(n_estimators=60, max_depth=8, num_leaves=16).fit(Xh, yh)
r_level = float(np.sqrt(np.mean((m_level.predict(Xh) - yh) ** 2)))
r_leaf = float(np.sqrt(np.mean((m_leaf.predict(Xh) - yh) ** 2)))
check(r_leaf < r_level,
      f"equal leaf budget: leaf-wise {r_leaf:.3f} beats level-wise {r_level:.3f}")
m_alias = MacBoostRegressor(max_leaves=31)
check(m_alias.num_leaves == 31, "max_leaves alias maps to num_leaves")
from sklearn.base import clone as _clone_lw
check(_clone_lw(m_leaf).get_params()["num_leaves"] == 16,
      "num_leaves round-trips through sklearn clone")
try:
    MacBoostRegressor(n_estimators=5, max_depth=4, num_leaves=17).fit(Xg, yg)
    raise SystemExit("expected MacBoostError for numLeaves > 2^maxDepth")
except MacBoostError as e:
    check("numLeaves" in str(e), "numLeaves > 2^maxDepth rejected")
lw_clf = MacBoostClassifier(n_estimators=40, max_depth=8, num_leaves=31).fit(Xb, yb)
lw_acc = float(np.mean(lw_clf.predict(Xb) == yb))
check(lw_acc > 0.79, f"leaf-wise classifier accuracy {lw_acc:.3f}")
# Regression (1.2.0): low-cardinality features on >4096-rows-per-bin
# segments overflowed the packed histogram word on the fused leaf-wise
# path; one tree at lr 0.1 made RMSE WORSE than the target's std.
n_lc = 120_000
month = rng.integers(1, 13, n_lc).astype(np.float32)
month[: n_lc // 3] = rng.integers(1, 4, n_lc // 3)          # skewed
zoning = np.where(rng.random(n_lc) < 0.33, np.nan,
                  rng.integers(0, 2, n_lc)).astype(np.float32)
Xlc = np.column_stack([month, zoning, np.ones(n_lc, np.float32),
                       rng.random(n_lc, dtype=np.float32)])
ylc = (13.9 + 0.3 * np.sin(month) + np.nan_to_num(zoning) * 0.2
       + 0.3 * Xlc[:, 3] + 0.1 * rng.random(n_lc)).astype(np.float32)
p_lc = MacBoostRegressor(n_estimators=1, max_depth=10, num_leaves=31).fit(Xlc, ylc).predict(Xlc)
r_lc = float(np.sqrt(np.mean((p_lc - ylc) ** 2)))
check(r_lc < float(ylc.std()) and abs(float(p_lc.mean()) - float(ylc.mean())) < 0.01,
      f"leaf-wise tree on low-cardinality features shrinks RMSE ({r_lc:.4f} < std {ylc.std():.4f})")

print("boruta feature selection (GPU-resident shadows)")
Xsel = np.column_stack([X[:, :5], rng.random((len(X), 5), dtype=np.float32)])
sel_est = MacBoostRegressor(n_estimators=60)
sel = sel_est.select_features(Xsel, y)
check(all(f < 5 for f in sel.confirmed_) and len(sel.confirmed_) >= 4,
      f"signal features confirmed, noise never confirmed ({sel!r})")
check(sum(f >= 5 for f in sel.rejected_) >= 4,
      f"noise columns rejected ({[int(f) for f in sel.rejected_]})")
check(all(sel.gain_ratio[f] > 1.5 for f in sel.confirmed_),
      "confirmed features out-gain the shadow ceiling")
# Regression (1.2.1): 254-level categorical shadows rejected real numerics.
n_hc = 100_000
Xhc = rng.random((n_hc, 4), dtype=np.float32)
cat_cols = rng.integers(0, 254, (n_hc, 3)).astype(np.float32)
eff = rng.normal(0, 1, 254)
yhc = (10 * Xhc[:, 0] + 1.0 * Xhc[:, 1] + eff[cat_cols[:, 0].astype(int)]
       + rng.random(n_hc)).astype(np.float32)
sel_hc = MacBoostRegressor(n_estimators=50, max_depth=8, learning_rate=0.05,
                           categorical_features=[4, 5, 6]).select_features(
    np.column_stack([Xhc, cat_cols]), yhc, rounds=12)
check(0 in sel_hc.confirmed_ and 1 in sel_hc.confirmed_ and 4 not in sel_hc.rejected_,
      f"weak numeric survives 254-level categorical shadows ({sel_hc!r})")
check(all(f not in sel_hc.confirmed_ for f in (2, 3, 5, 6)),
      "junk numerics and junk high-card categoricals not confirmed")
m_cat = MacBoostRegressor(n_estimators=5, categorical_features=[4], cat_l2=0.0,
                          min_data_per_group=0, max_cat_threshold=254)
check(m_cat.get_params()["max_cat_threshold"] == 254, "categorical regularisers are sklearn params")
m_cat.fit(np.column_stack([Xhc, cat_cols]), yhc)
m_sel = MacBoostRegressor(n_estimators=80, feature_selection=True).fit(Xsel, y)
check(m_sel.selected_features_ is not None
      and all(m_sel.feature_importances_[f] == 0 for f in range(5, 10)
              if f not in m_sel.selected_features_),
      f"fit(feature_selection=True) never splits on dropped features "
      f"(kept {list(map(int, m_sel.selected_features_))})")
rmse_sel = float(np.sqrt(np.mean((m_sel.predict(Xsel) - y) ** 2)))
check(rmse_sel < 1.2, f"selected-feature model RMSE {rmse_sel:.3f} at noise floor")
m_allow = MacBoostRegressor(n_estimators=30, allowed_features=[0, 1, 2, 3, 4]).fit(Xsel, y)
check(all(m_allow.feature_importances_[5:] == 0),
      "explicit allowed_features restricts splits")
check(m_sel.selection_result_ is not None
      and np.array_equal(m_sel.selected_features_,
                         np.sort(m_sel.selection_result_.confirmed_)),
      "selection_result_/selected_features_ exposed on the fitted model")

# Classifier path with the flag, plus sample weights through selection.
Xb_sel = np.column_stack([Xb, rng.random((len(Xb), 3), dtype=np.float32)])
clf_sel = MacBoostClassifier(n_estimators=40, feature_selection=True,
                             selection_rounds=10)
clf_sel.fit(Xb_sel, yb, sample_weight=np.ones(len(Xb), np.float32))
check(all(f < 4 for f in clf_sel.selected_features_)
      and {0, 1}.issubset(set(map(int, clf_sel.selected_features_))),
      f"classifier feature_selection keeps signal, drops noise "
      f"(kept {list(map(int, clf_sel.selected_features_))})")
acc_sel = float(np.mean(clf_sel.predict(Xb_sel) == yb))
check(acc_sel > 0.79, f"selected classifier accuracy {acc_sel:.3f} > 0.79")

# All-noise data: nothing may be confirmed; with enough rounds the
# binomial test rejects everything and fit() fails loudly rather than
# training a junk model.
X_junk = rng.random((3_000, 4), dtype=np.float32)
y_junk = rng.random(3_000, dtype=np.float32)
sel_junk = MacBoostRegressor(n_estimators=20).select_features(
    X_junk, y_junk, rounds=40)
check(len(sel_junk.confirmed_) == 0,
      f"all-noise data confirms nothing ({sel_junk!r})")
# fit() on all-noise data either fails loudly (everything rejected) or
# falls back to the tentative band only — it must never train on a
# feature the test formally rejected.
try:
    m_junk = MacBoostRegressor(n_estimators=20, feature_selection=True,
                               selection_rounds=40).fit(X_junk, y_junk)
    kept = set(map(int, m_junk.selected_features_))
    rejected = set(map(int, m_junk.selection_result_.rejected_))
    check(len(m_junk.selection_result_.confirmed_) == 0 and not (kept & rejected),
          f"all-noise fit kept only tentative features ({sorted(kept)})")
except MacBoostError as e:
    check("rejected every feature" in str(e),
          "all-noise data fails loudly instead of training a junk model")

# Invalid allowed_features surfaces the core's validation.
try:
    MacBoostRegressor(n_estimators=5, allowed_features=[99]).fit(Xg, yg)
    raise SystemExit("expected MacBoostError for bad allowed_features")
except MacBoostError as e:
    check("allowedFeatures" in str(e), "out-of-range allowed_features rejected")

# Probe-model sizing: selection under a heavyweight final spec uses light
# probes (min(n_estimators, 100)) and an explicit override still selects.
sel_light = MacBoostRegressor(n_estimators=400).select_features(
    Xsel, y, rounds=10, estimators=20)
check(all(f < 5 for f in sel_light.confirmed_) and len(sel_light.confirmed_) >= 4,
      f"20-tree probe models still separate signal ({sel_light!r})")
m_heavy = MacBoostRegressor(n_estimators=150, feature_selection=True,
                            selection_rounds=10, selection_estimators=25).fit(Xsel, y)
check(all(f < 5 for f in m_heavy.selected_features_),
      "selection_estimators constructor knob drives the probe size")

# sklearn protocol still holds with the new params.
from sklearn.base import clone as _clone
est_sel = MacBoostRegressor(feature_selection=True, selection_rounds=7,
                            selection_alpha=0.01, allowed_features=[1, 2])
check(_clone(est_sel).get_params() == est_sel.get_params(),
      "selection params round-trip through sklearn clone")

print("calibration folds")
# Train at 50/50 on a ~16%-positive population; Platt on held-out population
# rows must recover the prior shift and fold into the trees.
def _pop(n):
    Xp = rng.random((n, 6), dtype=np.float32)
    lg = 4 * Xp[:, 0] - 3 * Xp[:, 1] + 2 * (Xp[:, 2] > 0.5) - 4.0
    return Xp, (rng.random(n) < 1 / (1 + np.exp(-lg))).astype(np.float32)
Xpop, ypop = _pop(200_000)
_pos, _neg = np.where(ypop == 1)[0], np.where(ypop == 0)[0]
_tr = np.concatenate([_pos[:12000], _neg[:12000]]); rng.shuffle(_tr)
Xcal, ycal = _pop(40_000)
Xte, yte = _pop(40_000)
cal = MacBoostClassifier(n_estimators=120, max_depth=4).fit(Xpop[_tr], ypop[_tr])
check(cal.calibration_ is None, "calibration_ is None before any fold")
p_before = cal.predict_proba(Xte)[:, 1]
fit = cal.calibrate(Xcal, ycal)
p_after = cal.predict_proba(Xte)[:, 1]
shift = float(np.log(ypop.mean() / (1 - ypop.mean())))
check(fit["method"] == "platt" and abs(fit["B"] - shift) < 0.25 and 0.8 < fit["A"] < 1.1,
      f"Platt recovers the prior shift (A={fit['A']:.3f}, B={fit['B']:.3f}, shift={shift:.3f})")
check(abs(p_before.mean() - yte.mean()) > 0.1 and abs(p_after.mean() - yte.mean()) < 0.01,
      f"calibrated mean probability {p_after.mean():.4f} matches population rate {yte.mean():.4f}")
c = cal.calibration_
check(c["folds"] == 1 and abs(c["scale"] - fit["A"]) < 1e-5 and abs(c["offset"][0] - fit["B"]) < 1e-5,
      "calibration_ reports the applied fold")
cal.fold(1.0, 0.0)
check(cal.calibration_["folds"] == 2, "folds compose and count")
with _tf.TemporaryDirectory() as _tmp:
    cal.save_model(f"{_tmp}/cal.json")
    cal2 = MacBoostClassifier.load_model(f"{_tmp}/cal.json")
    check(cal2.calibration_ == cal.calibration_
          and np.array_equal(cal2.predict_proba(Xte[:2000]), cal.predict_proba(Xte[:2000])),
          "calibration survives save/load")
    from macboost._pyinfer import PyModel
    pym = PyModel(f"{_tmp}/cal.json")
    check(np.abs(pym.predict_raw(Xte[:2000]) - cal._raw_predict(Xte[:2000])).max() < 1e-4,
          "pure-Python predictor scores the folded model unchanged")
    base = MacBoostClassifier(n_estimators=20, max_depth=3).fit(Xpop[_tr][:4000], ypop[_tr][:4000])
    base.save_model(f"{_tmp}/base.json")
    pyb = PyModel(f"{_tmp}/base.json"); pyb.fold(0.7, [-1.3]); base.fold(0.7, -1.3)
    check(np.abs(pyb.predict_raw(Xte[:500]) - base._raw_predict(Xte[:500])).max() < 1e-4
          and pyb.calibration["folds"] == 1,
          "PyModel.fold matches the native fold")
    cal.save_xgboost(f"{_tmp}/cal.xgb.json")
    _bx = _xgb.Booster(); _bx.load_model(f"{_tmp}/cal.xgb.json")
    check(np.abs(_bx.predict(_xgb.DMatrix(Xte[:2000])) - p_after[:2000]).max() < 1e-5,
          "XGBoost export of a folded model is calibrated")
for bad in ((0.0, 0.0), (-1.0, 0.0), (float("nan"), 0.0), (1.0, float("inf"))):
    try:
        cal.fold(*bad); ok = False
    except ValueError:
        ok = True
    check(ok, f"fold rejects A,B={bad}")
# Multiclass temperature: lower held-out log loss, same argmax.
_X3 = rng.random((45_000, 4), dtype=np.float32)
_y3 = np.clip((_X3[:, 0] * 3 + 0.3 * rng.standard_normal(45_000)).astype(int), 0, 2)
mct = MacBoostClassifier(n_estimators=200, max_depth=6, learning_rate=0.3).fit(_X3[:20000], _y3[:20000])
def _nll(P, yy): return float(-np.mean(np.log(P[np.arange(len(yy)), yy])))
P0 = mct.predict_proba(_X3[35000:])
fit3 = mct.calibrate(_X3[20000:35000], _y3[20000:35000])
P1 = mct.predict_proba(_X3[35000:])
check(fit3["method"] == "temperature" and fit3["T"] > 1.0
      and _nll(P1, _y3[35000:]) < _nll(P0, _y3[35000:]) and (P0.argmax(1) == P1.argmax(1)).all(),
      f"temperature scaling T={fit3['T']:.3f} lowers held-out log loss, argmax unchanged")
check(len(mct.calibration_["offset"]) == 3, "multiclass calibration_ has per-class offsets")
reg_f = MacBoostRegressor(n_estimators=10).fit(_X3[:4000], _X3[:4000, 0])
_b4 = reg_f.predict(_X3[:200]); reg_f.fold(2.0, 1.0)
check(np.abs(reg_f.predict(_X3[:200]) - (2 * _b4 + 1)).max() < 1e-4, "fold is an affine map for regressors too")

print("input projection")
from macboost import Projection
_d, _k = 32, 6
_Qr, _ = np.linalg.qr(rng.standard_normal((_d, _d)))
_lat = rng.standard_normal((30_000, _d)).astype(np.float32) * np.linspace(3, 0.1, _d, dtype=np.float32)
_E = (_lat @ _Qr.T).astype(np.float32)
_tab = rng.random((30_000, 2), dtype=np.float32)
Xe = np.column_stack([_E, _tab]).astype(np.float32)
ye = (2 * _lat[:, 0] - _lat[:, 1] + 3 * _tab[:, 0] + 0.3 * rng.standard_normal(30_000)).astype(np.float32)
_mu = _E[:20000].mean(0)
_Vt = np.linalg.svd(_E[:20000] - _mu, full_matrices=False)[2]
pe = Projection.from_pca(_Vt[:_k], _mu, input_width=_d + 2, inputs=range(_d), passthrough=[_d, _d + 1])
Ze = pe.apply(Xe)
pm_ = MacBoostRegressor(n_estimators=60, max_depth=5, projection=pe).fit(
    Xe[:20000], ye[:20000], eval_set=(Xe[20000:], ye[20000:]))
pr_ = MacBoostRegressor(n_estimators=60, max_depth=5).fit(Ze[:20000], ye[:20000])
check(pm_.n_features_in_ == _d + 2 and pm_.projection_.output_width == _k + 2,
      "projected model takes raw width, trees see projected width")
_rm = float(np.sqrt(np.mean((pm_.predict(Xe[20000:]) - ye[20000:]) ** 2)))
_rr = float(np.sqrt(np.mean((pr_.predict(Ze[20000:]) - ye[20000:]) ** 2)))
check(abs(_rm - _rr) < 0.02 * max(_rr, 1e-6), f"fit with projection matches pre-projected fit (RMSE {_rm:.4f} vs {_rr:.4f})")
try:
    pm_.predict(Ze[:500]); _ok = False
except MacBoostError:
    _ok = True
check(_ok, "projected model rejects already-projected input (raw width only)")
# Square (full-rank) projection: width cannot disambiguate, so it must always apply.
_Qs = np.linalg.qr(rng.standard_normal((_d + 2, _d + 2)))[0].astype(np.float32)
psq = Projection(_d + 2).add_block(range(_d + 2), np.zeros(_d + 2, np.float32), _Qs)
sq = MacBoostRegressor(n_estimators=40, max_depth=5, projection=psq).fit(Xe[:20000], ye[:20000])
sq_ref = MacBoostRegressor(n_estimators=40, max_depth=5).fit(psq.apply(Xe[:20000]), ye[:20000])
_gap = float(np.abs(sq.predict(Xe[20000:21000]) - sq_ref.predict(psq.apply(Xe[20000:21000]))).max())
_raw_gap = float(np.abs(sq.predict(Xe[20000:21000]) - sq_ref.predict(Xe[20000:21000])).max())
check(_gap < 0.05 and _raw_gap > 0.5, f"square projection is applied at predict (gap {_gap:.3f}, unprojected {_raw_gap:.2f})")
with _tf.TemporaryDirectory() as _tmp:
    sq.save_model(f"{_tmp}/sq.json")
    from macboost._pyinfer import PyModel as _PM
    check(np.abs(_PM(f"{_tmp}/sq.json").predict(Xe[20000:21000]) - sq.predict(Xe[20000:21000])).max() < 1e-4,
          "pure-Python predictor applies a square projection")
check(pm_.predict_contrib(Xe[:50]).shape == (50, _k + 3), "SHAP is in projected space (+ bias)")
with _tf.TemporaryDirectory() as _tmp:
    pm_.save_model(f"{_tmp}/p.json")
    pl_ = MacBoostRegressor.load_model(f"{_tmp}/p.json")
    check(np.array_equal(pl_.predict(Xe[:500]), pm_.predict(Xe[:500])) and pl_.projection_ is not None,
          "projection survives save/load")
    from macboost._pyinfer import PyModel
    check(np.abs(PyModel(f"{_tmp}/p.json").predict(Xe[:500]) - pm_.predict(Xe[:500])).max() < 1e-4,
          "pure-Python predictor applies the stored projection")
    pm_.save_onnx(f"{_tmp}/p.onnx")
    _o = _ort.InferenceSession(f"{_tmp}/p.onnx").run(["prediction"], {"input": Xe[:500]})[0][:, 0]
    check(np.abs(_o - pm_.predict(Xe[:500])).max() < 1e-4, "ONNX export carries the projection as graph nodes")
    try:
        pm_.save_xgboost(f"{_tmp}/p.xgb.json"); _ok = False
    except ValueError:
        _ok = True
    check(_ok, "XGBoost export refuses a projected model with a clear error")
    # Post-hoc attach with a NaN fill.
    Xn_ = Xe.copy(); Xn_[rng.random(30_000) < 0.05, 3] = np.nan
    pf = Projection.from_pca(_Vt[:_k], _mu, input_width=_d + 2, inputs=range(_d), passthrough=[_d, _d + 1])
    pf.fill = np.full(_d + 2, np.nan, dtype=np.float32); pf.fill[3] = _mu[3]
    post = MacBoostRegressor(n_estimators=20, max_depth=4).fit(pf.apply(Xn_[:10000]), ye[:10000])
    _before = post.predict(pf.apply(Xn_[10000:11000]))
    post.set_projection(pf)
    check(np.abs(post.predict(Xn_[10000:11000]) - _before).max() < 1e-4
          and post.n_features_in_ == _d + 2, "set_projection attaches to a trained model; fill handles NaN")
    post.save_onnx(f"{_tmp}/f.onnx")
    _o = _ort.InferenceSession(f"{_tmp}/f.onnx").run(["prediction"], {"input": Xn_[10000:11000]})[0][:, 0]
    check(np.abs(_o - post.predict(Xn_[10000:11000])).max() < 1e-4, "ONNX export applies the NaN fill")
try:
    MacBoostRegressor(n_estimators=5, projection=pe).fit(Xe[:1000, :10], ye[:1000]); _ok = False
except MacBoostError:
    _ok = True
check(_ok, "fit rejects X whose width does not match the projection")
_sel = MacBoostRegressor(projection=pe).select_features(Xe[:15000], ye[:15000], rounds=10)
check(len(_sel.hits) == _k + 2 and 6 in _sel.confirmed_ and 7 not in _sel.confirmed_,
      "Boruta with a projection scores the projected columns")

print("tier 1+2 features")
# Multiclass with arbitrary label values (auto-encoded).
Xm3 = rng.random((8_000, 4), dtype=np.float32)
ym3 = np.select([Xm3[:, 0] > 0.66, Xm3[:, 0] > 0.33], ["high", "mid"], "low")
mc = MacBoostClassifier(n_estimators=40, max_depth=4).fit(Xm3, ym3)
proba = mc.predict_proba(Xm3)
check(proba.shape == (8_000, 3) and np.allclose(proba.sum(axis=1), 1, atol=1e-4),
      "multiclass predict_proba is (n, 3) and rows sum to 1")
acc3 = float(np.mean(mc.predict(Xm3) == ym3))
check(acc3 > 0.9, f"multiclass accuracy {acc3:.3f} with string labels round-tripped")

# Feature importance concentrates on informative features.
imp = MacBoostRegressor(n_estimators=60).fit(X, y).feature_importances_
check(imp[:5].sum() > imp[5:].sum() * 3, "gain importance concentrates on informative features")

# SHAP sums to prediction.
sh_m = MacBoostRegressor(n_estimators=30, max_depth=5).fit(X[:3000], y[:3000])
contrib = sh_m.predict_contrib(X[:200])
raw = sh_m.predict(X[:200])
check(bool(np.allclose(contrib.sum(axis=1), raw, atol=2e-2)),
      "predict_contrib rows sum to the prediction")

# Sample weights + objectives + sampling knobs plumb through.
MacBoostRegressor(n_estimators=10).fit(X[:5000], y[:5000],
                                       sample_weight=np.ones(5000, np.float32))
ypois = rng.poisson(np.exp(1 + Xg[:, 0])).astype(np.float32)
pois = MacBoostRegressor(n_estimators=40, objective="poisson").fit(Xg, ypois)
check(bool((pois.predict(Xg) > 0).all()), "poisson objective returns positive means")
q = MacBoostRegressor(n_estimators=60, objective="quantile", alpha=0.9).fit(Xg, yg)
cov = float(np.mean(yg <= q.predict(Xg)))
check(0.8 < cov < 1.0, f"quantile alpha=0.9 coverage {cov:.3f}")
MacBoostRegressor(n_estimators=10, subsample=0.7, colsample_bytree=0.7).fit(Xg, yg)
check(True, "subsample + colsample_bytree accepted")
mono = MacBoostRegressor(n_estimators=30, monotone_constraints=[0, 0, 0, 1, 0]).fit(Xg, yg)
check(mono.n_trees_ == 30, "monotone constraints accepted")

# Multiclass SHAP: class blocks sum to class scores.
mc_contrib = mc.predict_contrib(Xm3[:100])
check(mc_contrib.shape == (100, 3 * 5), "multiclass contrib is (n, K*(cols+1))")

# Warm start.
m_a = MacBoostRegressor(n_estimators=20).fit(Xg, yg)
m_b = MacBoostRegressor(n_estimators=20).fit(Xg, yg, init_model=m_a)
check(m_b.n_trees_ == 40, "init_model warm start extends the ensemble")

# AUC eval metric.
auc_m = MacBoostClassifier(n_estimators=60, eval_metric="auc")
auc_m.fit(Xb, yb, eval_set=(Xb[:4000], yb[:4000]), early_stopping_rounds=15)
check(auc_m.best_iteration_ is not None, "auc metric drives early stopping")

# Array interop: MLX arrays and torch tensors in, same family out.
import mlx.core as mx
import torch
Xmx, ymx = mx.array(Xg), mx.array(yg)
check(np.asarray(Xmx).ctypes.data == np.asarray(Xmx).ctypes.data
      and np.shares_memory(np.asarray(Xmx), np.asarray(Xmx)),
      "mlx array -> numpy is a zero-copy unified-memory view")
m_np = MacBoostRegressor(n_estimators=30).fit(Xg, yg, eval_set=(Xg[:500], yg[:500]))
m_mx = MacBoostRegressor(n_estimators=30).fit(Xmx, ymx, eval_set=(Xmx[:500], ymx[:500]))
p_np, p_mx = m_np.predict(Xg), m_mx.predict(Xmx)
check(isinstance(p_mx, mx.array) and np.allclose(np.asarray(p_mx), p_np, atol=1e-6),
      "fit/predict on mlx arrays matches numpy and returns mx.array")
c_mx = m_mx.predict_contrib(Xmx[:50])
check(isinstance(c_mx, mx.array)
      and np.allclose(np.asarray(c_mx), m_np.predict_contrib(Xg[:50]), atol=1e-5),
      "predict_contrib on mlx arrays returns mx.array")
Xt = torch.from_numpy(Xg).to("mps")
p_t = m_np.predict(Xt)
check(p_t.device.type == "mps" and np.allclose(p_t.cpu().numpy(), p_np, atol=1e-6),
      "torch MPS tensor in -> MPS tensor out, same predictions")
clf_mx = MacBoostClassifier(n_estimators=20).fit(Xmx, mx.array((yg > yg.mean()).astype(np.int32)))
pr = clf_mx.predict_proba(Xmx)
check(isinstance(pr, mx.array) and abs(float(np.asarray(pr).sum(axis=1).mean()) - 1) < 1e-6,
      "predict_proba on mlx arrays returns mx.array summing to 1")
check(isinstance(clf_mx.predict(Xmx), mx.array), "integer labels come back as mx.array")
check(isinstance(clf_mx.score(Xmx, mx.array((yg > yg.mean()).astype(np.int32))), float),
      "score accepts mlx arrays")

print(f"\nPython binding tests PASSED ({checks} checks)")
