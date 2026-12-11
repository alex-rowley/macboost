"""Pure-Python (numpy) inference over MacBoost model.json files.

Training requires the Metal core (Apple silicon), but a trained model is
just trees — this backend scores them anywhere Python runs, so models
trained on a Mac deploy to Linux with nothing but `pip install macboost`.
Semantics match the native predictor exactly: `x <= threshold` goes left,
NaN follows the learned default direction, categorical splits test bitmask
membership (unseen/out-of-range categories route like missing), and
poisson/tweedie outputs are exp-transformed.

Scoring is level-synchronous over the whole forest: trees are packed into
one flat node arena and a (rows, trees) position matrix advances every
row through every tree simultaneously, so a predict call costs
O(max_depth) numpy operations rather than O(trees * depth) — the
difference between milliseconds and microseconds per call once numpy op
overhead, not arithmetic, is the bottleneck.

Where the Linux wheel's compiled scorer (libmacboost_infer.so, built from
_infer.c) is present, the traversal runs there instead and only the leaf
values come back; the projection and the float64 sum across trees stay in
numpy, so both backends give bit-identical float32 output. Set
MACBOOST_INFER=numpy to force the numpy traversal, or MACBOOST_INFER_LIB to
a specific shared library.
"""

import ctypes
import json
import os
from pathlib import Path

import numpy as np

_LOG_LINK_OBJECTIVES = {5, 6}          # poisson, tweedie
_NODE_DTYPE = np.dtype([("feature", "<i4"), ("threshold", "<f4"), ("leaf", "<f4"),
                        ("flags", "u1"), ("pad", "u1", (3,))])
assert _NODE_DTYPE.itemsize == 16

_c_lib = None
_c_lib_tried = False


def _c_scorer():
    """The compiled traversal library, or None when unavailable or disabled."""
    global _c_lib, _c_lib_tried
    if _c_lib_tried:
        return _c_lib
    _c_lib_tried = True
    if os.environ.get("MACBOOST_INFER", "").lower() == "numpy":
        return None
    pkg = Path(__file__).resolve().parent
    candidates = []
    if env := os.environ.get("MACBOOST_INFER_LIB"):
        candidates.append(Path(env))
    candidates += [pkg / "libmacboost_infer.so", pkg / "libmacboost_infer.dylib"]
    for c in candidates:
        if not c.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(c))
            lib.macboost_infer_abi.restype = ctypes.c_int32
            if lib.macboost_infer_abi() != 2:
                continue
        except (OSError, AttributeError):
            continue
        lib.macboost_infer_leaves.restype = None
        lib.macboost_infer_leaves.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
        ]
        _c_lib = lib
        break
    return _c_lib


def c_scorer_available():
    """True when predictions will run through the compiled traversal."""
    return _c_scorer() is not None


class PyModel:
    """Reads the JSON written by MacBooster.save / save_model."""

    def __init__(self, path, backend=None):
        """`backend`: "c" or "numpy"; None picks "c" when the compiled
        scorer is available. Both give bit-identical output."""
        if backend not in (None, "c", "numpy"):
            raise ValueError("backend must be None, 'c' or 'numpy'")
        if backend == "c" and not c_scorer_available():
            raise OSError("compiled scorer (libmacboost_infer) not available")
        self.backend = backend or ("c" if c_scorer_available() else "numpy")
        if isinstance(path, (bytes, bytearray)):
            m = json.loads(path)
        else:
            with open(path) as fh:
                m = json.load(fh)
        if m.get("version") != 1:
            raise ValueError("unsupported model file version")
        self.objective = int(m["objective"])
        self.num_bins = int(m["numBins"])
        self.base_score = np.float32(m["baseScore"])
        self.num_features = int(m["numFeatures"])
        self.num_classes = int(m.get("numClasses") or 1)
        self.base_scores = np.asarray(
            m.get("baseScores") or [m["baseScore"]], dtype=np.float32)
        self.feature_names = m.get("featureNames")
        from .projection import Projection
        self.projection = Projection.from_dict(m.get("projection"))
        self._raw = m
        self.trees = []
        for t in m["trees"]:
            tree = {
                "feature": np.asarray(t["feature"], dtype=np.int64),
                "threshold": np.asarray(t["threshold"], dtype=np.float32),
                "leaf": np.asarray(t["leaf"], dtype=np.float32),
                "flags": np.asarray(t["flags"], dtype=np.uint8),
                "gain": np.asarray(t.get("gain") or [], dtype=np.float32),
            }
            mask = np.asarray(t.get("catMask") or [], dtype=np.uint64)
            tree["catMask"] = mask.reshape(-1, 8) if mask.size else None
            self.trees.append(tree)
        self._packed = None

    @property
    def num_trees(self):
        return len(self.trees)

    # Pickles carry the trees, not the packed arena, and re-pick the backend
    # on the receiving box (a "c" model may land where the library is absent).
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_packed"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.backend == "c" and not c_scorer_available():
            self.backend = "numpy"

    def _pack(self):
        """Flat forest arena: node arrays of every tree concatenated, plus
        per-tree offsets. Built once, on first predict."""
        if self._packed is None:
            sizes = np.array([t["feature"].size for t in self.trees],
                             dtype=np.int64)
            off = np.zeros(len(self.trees), dtype=np.int64)
            np.cumsum(sizes[:-1], out=off[1:])
            depth = 0
            for s in sizes:
                d = 0
                while (1 << (d + 1)) - 1 < s:
                    d += 1
                depth = max(depth, d)
            cat = None
            if any(t["catMask"] is not None for t in self.trees):
                cat = np.concatenate([
                    t["catMask"] if t["catMask"] is not None
                    else np.zeros((t["feature"].size, 8), dtype=np.uint64)
                    for t in self.trees])
            self._packed = {
                "off": off,
                "feature": np.concatenate([t["feature"] for t in self.trees]),
                "threshold": np.concatenate([t["threshold"] for t in self.trees]),
                "leaf": np.concatenate([t["leaf"] for t in self.trees]),
                "flags": np.concatenate([t["flags"] for t in self.trees]),
                "depth": depth,
                "catMask": cat,
            }
            if self.backend == "c":
                # 16-byte node records (MBNode in _infer.c) and 32-bit mask words.
                p = self._packed
                nodes = np.zeros(p["feature"].size, dtype=_NODE_DTYPE)
                nodes["feature"] = p["feature"]
                nodes["threshold"] = p["threshold"]
                nodes["leaf"] = p["leaf"]
                nodes["flags"] = p["flags"]
                p["nodes"] = nodes
                p["catMask32"] = None if cat is None else cat.astype(np.uint32)
        return self._packed

    def predict_raw(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.projection is not None:
            X = self.projection.apply(X)          # raises on a width mismatch
        if X.ndim != 2 or X.shape[1] != self.num_features:
            raise ValueError(
                f"X must be (n, {self.num_features}), got {X.shape}")
        n = X.shape[0]
        K = self.num_classes
        T = len(self.trees)
        out = np.tile(self.base_scores, (n, 1)).astype(np.float32)   # (n, K)
        if T == 0 or n == 0:
            return out[:, 0] if K == 1 else out
        p = self._pack()
        # (rows, trees) working set, chunked to bound peak memory.
        chunk = max(1, 2_000_000 // T)
        for s in range(0, n, chunk):
            Xc = X[s:s + chunk]
            m = Xc.shape[0]
            if self.backend == "c":
                contrib = self._c_leaves(Xc, p)
            else:
                contrib = self._numpy_leaves(Xc, p)      # (m, trees)
            oc = out[s:s + chunk]
            if K == 1:
                oc[:, 0] += contrib.sum(axis=1, dtype=np.float64) \
                    .astype(np.float32)
            else:
                for k in range(K):     # tree t scores class t % K
                    oc[:, k] += contrib[:, k::K].sum(axis=1, dtype=np.float64) \
                        .astype(np.float32)
        return out[:, 0] if K == 1 else out

    def _c_leaves(self, Xc, p):
        Xc = np.ascontiguousarray(Xc, dtype=np.float32)
        m, T = Xc.shape[0], p["off"].size
        out = np.empty((m, T), dtype=np.float32)
        cat = p["catMask32"]
        _c_scorer().macboost_infer_leaves(
            Xc.ctypes.data, m, Xc.shape[1], T, p["off"].ctypes.data,
            p["nodes"].ctypes.data, None if cat is None else cat.ctypes.data,
            self.num_bins, p["depth"], out.ctypes.data)
        return out

    def _numpy_leaves(self, Xc, p):
        off, feature, threshold = p["off"], p["feature"], p["threshold"]
        leaf, flags, cat = p["leaf"], p["flags"], p["catMask"]
        m, T = Xc.shape[0], off.size
        pos = np.broadcast_to(off, (m, T)).copy()   # global node ids
        for _ in range(p["depth"]):
            f = feature[pos]
            split = f >= 0
            if not split.any():
                break
            v = np.take_along_axis(Xc, np.where(split, f, 0), axis=1)
            fl = flags[pos]
            left = v <= threshold[pos]
            nan = np.isnan(v)
            if nan.any():
                left = np.where(nan, (fl & 1) != 0, left)
            if cat is not None:
                cat_nodes = (fl & 2) != 0
                if cat_nodes.any():
                    data_bins = self.num_bins - 1
                    c = np.where(np.isfinite(v), np.rint(v), -1) \
                          .astype(np.int64)
                    bad = (c < 0) | (c >= data_bins)
                    c = np.where(bad, data_bins, c)
                    words = cat[pos, c >> 5]
                    member = ((words >> (c & 31).astype(np.uint64)) & 1) \
                        .astype(bool)
                    left = np.where(cat_nodes, member, left)
            # children live at 2i+1 / 2i+2 in each tree's local heap
            local = pos - off
            pos = np.where(split, off + 2 * local + 1 + ~left, pos)
        return leaf[pos]                                 # (m, trees)

    def predict(self, X):
        out = self.predict_raw(X)
        if self.objective in _LOG_LINK_OBJECTIVES:
            out = np.exp(out)
        return out

    def fold(self, scale, offset):
        k = self.num_classes
        off = np.broadcast_to(np.asarray(offset, dtype=np.float32).ravel(), (k,)).copy()
        for i, tree in enumerate(self.trees):
            tree["leaf"] = (tree["leaf"] * np.float32(scale)).astype(np.float32)
            self._raw["trees"][i]["leaf"] = tree["leaf"].tolist()
        self.base_scores = (np.float32(scale) * self.base_scores + off).astype(np.float32)
        self.base_score = self.base_scores[0] if k == 1 else np.float32(scale) * self.base_score
        self._raw["baseScores"] = self.base_scores.tolist()
        self._raw["baseScore"] = float(self.base_score)
        c = self._raw.get("calibration")
        if c:
            c = {"scale": c["scale"] * scale,
                 "offset": (scale * np.asarray(c["offset"]) + off).tolist(),
                 "folds": c["folds"] + 1}
        else:
            c = {"scale": float(scale), "offset": off.tolist(), "folds": 1}
        self._raw["calibration"] = c
        self._packed = None

    @property
    def calibration(self):
        return self._raw.get("calibration")

    def feature_importance(self, importance_type="gain"):
        imp = np.zeros(self.num_features, dtype=np.float32)
        for tree in self.trees:
            splits = tree["feature"] >= 0
            feats = tree["feature"][splits]
            if importance_type == "split":
                np.add.at(imp, feats, 1)
            else:
                np.add.at(imp, feats, tree["gain"][splits]
                          if tree["gain"].size else 0)
        return imp

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self._raw, fh)
