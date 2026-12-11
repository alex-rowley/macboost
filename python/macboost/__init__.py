"""macboost — gradient boosted trees on Apple-silicon GPUs (Metal).

Scikit-learn-compatible estimators backed by the Swift/Metal core:

    from macboost import MacBoostRegressor
    model = MacBoostRegressor(n_estimators=200, max_depth=6)
    model.fit(X_train, y_train, eval_set=(X_valid, y_valid),
              early_stopping_rounds=50)
    preds = model.predict(X_test)

Parameter names follow the dialect LightGBM's and XGBoost's sklearn wrappers
share; the well-known native spellings (num_iterations, eta, gamma,
lambda_l2, ...) are accepted as aliases. get_params/set_params implement the
scikit-learn estimator protocol, so clone, Pipeline, GridSearchCV and
cross_val_score work.

Calibration folds into the trees: model.fold(A, B) applies margin' = A*margin
+ B in place (Platt, temperature, prior shift), and classifier.calibrate(X, y)
fits it on held-out rows. The result is an ordinary model file.

An affine input projection (PCA, scalers) can be stored in the model too:
MacBoostRegressor(projection=Projection.from_pca(...)) or
model.set_projection(...). Raw-width X goes in at fit and predict.
"""

import numpy as np

from . import _core, _interop
from ._core import MacBoostError

# scikit-learn is optional: when present, inheriting its base classes gives
# full estimator-protocol compliance (__sklearn_tags__, clone, CV tooling).
try:
    from sklearn.base import BaseEstimator as _SkBase
    from sklearn.base import ClassifierMixin as _SkClassifier
    from sklearn.base import RegressorMixin as _SkRegressor
except ImportError:
    class _SkBase: pass
    class _SkRegressor: pass
    class _SkClassifier: pass

from .projection import Projection

__all__ = ["MacBoostRegressor", "MacBoostClassifier", "MacBoostError", "Projection"]
__version__ = "1.7.0"

# Native LightGBM / XGBoost spellings -> canonical macboost names.
_ALIASES = {
    "num_trees": "n_estimators",
    "num_iterations": "n_estimators",
    "num_boost_round": "n_estimators",
    "num_round": "n_estimators",
    "eta": "learning_rate",
    "shrinkage_rate": "learning_rate",
    "lambda_l2": "reg_lambda",
    "reg_lambda_l2": "reg_lambda",
    "gamma": "min_split_gain",
    "min_split_loss": "min_split_gain",
    "min_gain_to_split": "min_split_gain",
    "min_sum_hessian_in_leaf": "min_child_weight",
    "max_bins": "max_bin",
    "max_leaves": "num_leaves",
    "categorical_feature": "categorical_features",
    "top_rate": "goss_top_rate",
    "other_rate": "goss_other_rate",
    "bagging_fraction": "subsample",
    "feature_fraction": "colsample_bytree",
    "colsample": "colsample_bytree",
    "eval_metric": "metric",
    "scale_pos_weight": "scale_pos_weight",
    "monotone_constraints": "monotone_constraints",
    "tweedie_variance_power": "tweedie_variance_power",
}

_PARAM_NAMES = (
    "n_estimators", "max_depth", "learning_rate", "num_leaves", "reg_lambda",
    "min_child_weight", "min_split_gain", "max_bin", "categorical_features", "projection",
    "cat_smooth", "cat_l2", "min_data_per_group", "max_cat_threshold",
    "early_stopping_rounds", "verbose",
    "goss", "goss_top_rate", "goss_other_rate",
    "objective", "alpha", "tweedie_variance_power", "scale_pos_weight",
    "subsample", "colsample_bytree", "monotone_constraints", "metric",
    "importance_type", "feature_selection", "selection_rounds",
    "selection_estimators", "selection_alpha", "allowed_features",
)


def _canonical(name):
    return _ALIASES.get(name, name)


class FeatureSelection:
    """Result of Boruta shadow selection. decision: 2=confirmed,
    1=tentative, 0=rejected per feature."""

    def __init__(self, hits, decision, gain_ratio, rounds):
        self.hits = hits
        self.decision = decision
        self.gain_ratio = gain_ratio
        self.rounds = rounds

    @property
    def confirmed_(self):
        return np.nonzero(self.decision == 2)[0]

    @property
    def tentative_(self):
        return np.nonzero(self.decision == 1)[0]

    @property
    def rejected_(self):
        return np.nonzero(self.decision == 0)[0]

    def __repr__(self):
        return (f"FeatureSelection(confirmed={[int(f) for f in self.confirmed_]}, "
                f"tentative={[int(f) for f in self.tentative_]}, "
                f"rejected={[int(f) for f in self.rejected_]}, rounds={self.rounds})")


class _BaseBooster:
    _objective = "regression"

    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1,
                 num_leaves=None,
                 reg_lambda=1.0, min_child_weight=1.0, min_split_gain=0.0,
                 max_bin=256, categorical_features=None, cat_smooth=10.0,
                 cat_l2=10.0, min_data_per_group=100, max_cat_threshold=32,
                 early_stopping_rounds=0, verbose=False,
                 goss=False, goss_top_rate=0.2, goss_other_rate=0.1,
                 objective=None, alpha=0.9, tweedie_variance_power=1.5,
                 scale_pos_weight=1.0, subsample=1.0, colsample_bytree=1.0,
                 monotone_constraints=None, metric="auto",
                 importance_type="gain", projection=None, feature_selection=False,
                 selection_rounds=20, selection_estimators=None,
                 selection_alpha=0.05,
                 allowed_features=None, **aliases):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.min_split_gain = min_split_gain
        self.max_bin = max_bin
        self.categorical_features = categorical_features
        self.cat_smooth = cat_smooth
        self.cat_l2 = cat_l2
        self.min_data_per_group = min_data_per_group
        self.max_cat_threshold = max_cat_threshold
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose
        self.goss = goss
        self.goss_top_rate = goss_top_rate
        self.goss_other_rate = goss_other_rate
        self.objective = objective
        self.alpha = alpha
        self.tweedie_variance_power = tweedie_variance_power
        self.scale_pos_weight = scale_pos_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.monotone_constraints = monotone_constraints
        self.metric = metric
        self.importance_type = importance_type
        self.projection = projection
        self.feature_selection = feature_selection
        self.selection_rounds = selection_rounds
        self.selection_estimators = selection_estimators
        self.selection_alpha = selection_alpha
        self.allowed_features = allowed_features
        self._handle = None
        self.classes_ = None
        for key, value in aliases.items():
            canon = _canonical(key)
            if canon not in _PARAM_NAMES:
                raise TypeError(f"unknown parameter '{key}'")
            setattr(self, canon, value)

    # -- scikit-learn estimator protocol ---------------------------------
    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in _PARAM_NAMES}

    def set_params(self, **params):
        for key, value in params.items():
            canon = _canonical(key)
            if canon not in _PARAM_NAMES:
                raise ValueError(f"unknown parameter '{key}' for {type(self).__name__}")
            setattr(self, canon, value)
        return self

    # ---------------------------------------------------------------------
    def _config(self, early_stopping_rounds, eval_every):
        objective = self.objective or self._objective
        cfg = {
            "num_trees": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "min_split_gain": self.min_split_gain,
            "num_bins": self.max_bin,
            "objective": objective,
            "cat_smooth": self.cat_smooth,
            "cat_l2": self.cat_l2,
            "min_data_per_group": self.min_data_per_group,
            "max_cat_threshold": self.max_cat_threshold,
            "early_stopping_rounds": early_stopping_rounds,
            "eval_every": eval_every,
            "verbose": self.verbose,
            "goss": self.goss,
            "goss_top_rate": self.goss_top_rate,
            "goss_other_rate": self.goss_other_rate,
            "alpha": self.alpha,
            "tweedie_variance_power": self.tweedie_variance_power,
            "scale_pos_weight": self.scale_pos_weight,
            "subsample": self.subsample,
            "feature_fraction": self.colsample_bytree,
        }
        if self.metric and self.metric != "auto":
            cfg["metric"] = self.metric
        if self.monotone_constraints:
            cfg["monotone_constraints"] = list(self.monotone_constraints)
        if self.categorical_features:
            cfg["categorical_features"] = list(self.categorical_features)
        if self.allowed_features is not None:
            cfg["allowed_features"] = [int(f) for f in self.allowed_features]
        if self.num_leaves:
            cfg["num_leaves"] = int(self.num_leaves)
        proj = Projection.coerce(self.projection)
        if proj is not None:
            cfg["projection"] = proj.to_dict()
        return cfg

    def select_features(self, X, y, sample_weight=None, rounds=None,
                        estimators=None, alpha=None, seed=0):
        """Boruta shadow-feature selection, GPU-resident: each round
        trains on [X | permuted copies of X] (shadows exist only as GPU
        bin bytes) and a feature is confirmed / rejected by a binomial
        test on how often its gain beats the best shadow. Returns a
        FeatureSelection; use fit(feature_selection=True) to select and
        train in one call.

        The probe models default to min(n_estimators, 100) rounds —
        Boruta needs gain-vs-shadow votes, not converged ensembles.
        Override with `estimators` (or `selection_estimators` in the
        constructor) to trade selection cost against vote stability."""
        if not _core.native_available():
            raise MacBoostError(
                "feature selection requires the native Metal core "
                "(Apple silicon, macOS 15+)")
        cfg = self._config(0, 0)
        cfg.pop("allowed_features", None)
        X, y = _interop.to_numpy(X), _interop.to_numpy(y)
        proj = Projection.coerce(cfg.pop("projection", None))
        if proj is not None:                 # select in projected space
            X = proj.apply(X)
        sample_weight = _interop.to_numpy(sample_weight)
        y = self._encode_labels(y)
        if self.classes_ is not None and len(self.classes_) > 2:
            cfg["objective"] = "multiclass"
            cfg["num_class"] = len(self.classes_)
        if estimators is None:
            estimators = self.selection_estimators
        hits, decision, ratio = _core.select_features(
            cfg, X, y, sample_weight,
            rounds=rounds if rounds is not None else self.selection_rounds,
            trees=int(estimators) if estimators else 0,
            alpha=alpha if alpha is not None else self.selection_alpha,
            seed=seed)
        return FeatureSelection(hits=hits, decision=decision, gain_ratio=ratio,
                                rounds=rounds if rounds is not None
                                else self.selection_rounds)

    def fit(self, X, y, eval_set=None, early_stopping_rounds=None, eval_every=0,
            sample_weight=None, init_model=None):
        if not _core.native_available():
            raise MacBoostError(
                "training requires the native Metal core (Apple silicon, "
                "macOS 15+). This install supports inference only — use "
                "load_model() to score models trained on a Mac.")
        """Train. X: (n, f) array; NaN marks missing values. Columns listed
        in categorical_features must hold integer category ids.

        eval_set: (X_valid, y_valid) tuple, or [(X_valid, y_valid)] in the
        LightGBM/XGBoost list style. early_stopping_rounds here overrides
        the constructor value (both places accepted, like XGBoost)."""
        X, y = _interop.to_numpy(X), _interop.to_numpy(y)
        sample_weight = _interop.to_numpy(sample_weight)
        if isinstance(eval_set, list):
            if len(eval_set) != 1:
                raise ValueError("only a single eval_set is supported")
            eval_set = eval_set[0]
        if eval_set is not None:
            eval_set = tuple(_interop.to_numpy(a) for a in eval_set)
        rounds = (self.early_stopping_rounds if early_stopping_rounds is None
                  else early_stopping_rounds)
        if rounds and eval_set is None:
            raise ValueError("early stopping requires an eval_set")
        selection = None
        if self.feature_selection:
            selection = self.select_features(X, y, sample_weight=sample_weight)
            keep = selection.confirmed_
            if len(keep) == 0:
                keep = np.concatenate([selection.confirmed_, selection.tentative_])
            if len(keep) == 0:
                raise MacBoostError(
                    "feature selection rejected every feature; the data "
                    "may carry no signal (inspect select_features() output)")
        cfg = self._config(rounds, eval_every)
        if self.feature_selection:
            cfg["allowed_features"] = [int(f) for f in keep]
        y = self._encode_labels(y)
        if eval_set is not None and self.classes_ is not None and len(self.classes_) > 0:
            ev = eval_set if not isinstance(eval_set, list) else eval_set[0]
            eval_set = (ev[0], self._transform_labels(ev[1]))
        if self.classes_ is not None and len(self.classes_) > 2:
            cfg["objective"] = "multiclass"
            cfg["num_class"] = len(self.classes_)
        import tempfile as _tmp
        init_path = None
        if init_model is not None:
            if isinstance(init_model, (str, bytes)) or hasattr(init_model, "__fspath__"):
                cfg["init_model"] = str(init_model)
            else:
                fd = _tmp.NamedTemporaryFile(suffix=".json", delete=False)
                init_path = fd.name
                fd.close()
                init_model.save_model(init_path)
                cfg["init_model"] = init_path
        try:
            self._handle = _core.train(cfg, X, y, eval_set, sample_weight)
        finally:
            if init_path:
                import os as _os
                _os.unlink(init_path)
        import warnings as _warnings
        for w in _core.warnings_of(self._handle):
            _warnings.warn(w, UserWarning, stacklevel=2)
        self.selection_result_ = selection
        self.selected_features_ = (None if selection is None
                                   else np.asarray(sorted(int(f) for f in keep)))
        return self

    def _raw_predict(self, X):
        X = _interop.to_numpy(X)
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.predict_raw(np.asarray(X, dtype=np.float32))
        if self._handle is None:
            raise MacBoostError("model is not fitted; call fit() or load_model()")
        return _core.predict(self._handle, X)

    def _encode_labels(self, y):
        return np.asarray(y, dtype=np.float32).ravel()

    def _transform_labels(self, y):
        return y

    def feature_importance(self, importance_type=None):
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.feature_importance(
                importance_type or self.importance_type)
        if self._handle is None:
            raise MacBoostError("model is not fitted")
        return _core.feature_importance(
            self._handle, importance_type or self.importance_type)

    @property
    def feature_importances_(self):
        return self.feature_importance()

    def predict_contrib(self, X):
        """SHAP contributions, rows x (n_features + 1); the last column is
        the expected value. Rows sum to the raw prediction."""
        if getattr(self, "_pymodel", None) is not None:
            raise MacBoostError(
                "predict_contrib requires the native core; export the model "
                "or score contributions on a Mac")
        if self._handle is None:
            raise MacBoostError("model is not fitted")
        return _interop.wrapper_for(X)(
            _core.predict_contrib(self._handle, _interop.to_numpy(X)))

    def fold(self, A, B=0.0):
        """Fold margin' = A*margin + B into the trees in place. B is a scalar
        or one value per class. Exact for Platt (A, B), temperature (1/T, 0)
        and prior shift (1, logit(target_rate) - logit(train_rate))."""
        A = float(A)
        if not (np.isfinite(A) and A > 0):
            raise ValueError("A must be finite and > 0")
        B = np.asarray(B, dtype=np.float64).ravel()
        if B.size == 0 or not np.all(np.isfinite(B)):
            raise ValueError("B must be finite")
        if getattr(self, "_pymodel", None) is not None:
            self._pymodel.fold(A, B)
        elif self._handle is None:
            raise MacBoostError("model is not fitted")
        else:
            _core.fold(self._handle, A, B)
        return self

    @property
    def calibration_(self):
        """Composed fold applied so far ({scale, offset, folds}) or None."""
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.calibration
        if self._handle is None:
            return None
        return _core.calibration(self._handle)

    def save_xgboost(self, path):
        """Export as an XGBoost JSON model (xgboost >= 1.6) for deployment
        anywhere xgboost runs: identical predictions, native categorical
        splits, real covers and gains so TreeSHAP works on the export."""
        from . import export
        export.save_xgboost(self, path)

    def save_onnx(self, path):
        """Export as an ONNX model (ai.onnx.ml TreeEnsemble) scoreable by
        onnxruntime on any platform. Requires the `onnx` package."""
        from . import export
        export.save_onnx(self, path)

    def save_model(self, path):
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.save(path)
        if self._handle is None:
            raise MacBoostError("model is not fitted")
        _core.save(self._handle, path)

    @classmethod
    def load_model(cls, path):
        model = cls()
        if _core.native_available():
            model._handle = _core.load(path)
        else:
            # Pure-Python inference backend: works on any platform.
            from ._pyinfer import PyModel
            model._pymodel = PyModel(path)
        return model

    # pickle / deepcopy: the native handle travels as model bytes and is
    # rebuilt on the other side, falling back to the pure-Python scorer.
    def __getstate__(self):
        state = self.__dict__.copy()
        if state.get("_handle") is not None:
            state["_model_bytes"] = _core.to_bytes(state.pop("_handle"))
        return state

    def __setstate__(self, state):
        blob = state.pop("_model_bytes", None)
        self.__dict__.update(state)
        self._handle = None
        if blob is not None:
            if _core.native_available():
                self._handle = _core.from_bytes(blob)
            else:
                from ._pyinfer import PyModel
                self._pymodel = PyModel(blob)

    @property
    def n_trees_(self):
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.num_trees
        return _core.num_trees(self._handle) if self._handle else 0

    @property
    def inference_backend(self):
        """Which scorer predict() runs on: "metal" (the Swift core), "c"
        (the compiled traversal in the Linux wheel) or "numpy". None when
        the model is not fitted."""
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.backend
        return "metal" if self._handle is not None else None

    @property
    def n_features_in_(self):
        """Raw input width (the projection's input width when one is set)."""
        if getattr(self, "_pymodel", None) is not None:
            pm = self._pymodel
            return pm.projection.input_width if pm.projection is not None else pm.num_features
        return _core.input_width(self._handle) if self._handle else 0

    def set_projection(self, projection):
        """Attach an affine input map (macboost.Projection or its dict form,
        None to clear) to a trained model whose trees were built on the
        projected columns. Raw-width X goes in from then on."""
        proj = Projection.coerce(projection)
        d = None if proj is None else proj.to_dict()
        if getattr(self, "_pymodel", None) is not None:
            pm = self._pymodel
            if proj is not None and proj.output_width != pm.num_features:
                raise ValueError(f"projection produces {proj.output_width} columns, "
                                 f"model has {pm.num_features} features")
            pm.projection = proj
            if d is None:
                pm._raw.pop("projection", None)
            else:
                pm._raw["projection"] = d
        elif self._handle is None:
            raise MacBoostError("model is not fitted")
        else:
            _core.set_projection(self._handle, d)
        return self

    @property
    def projection_(self):
        """The stored input projection (macboost.Projection) or None."""
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.projection
        if self._handle is None:
            return None
        return Projection.from_dict(_core.projection(self._handle))

    # Back-compat spelling.
    n_features_ = n_features_in_

    @property
    def best_iteration_(self):
        best = _core.best_iteration(self._handle) if self._handle else 0
        return best or None


class MacBoostRegressor(_SkRegressor, _BaseBooster, _SkBase):
    _objective = "regression"
    _estimator_type = "regressor"

    def predict(self, X):
        wrap = _interop.wrapper_for(X)
        if getattr(self, "_pymodel", None) is not None:
            return wrap(self._pymodel.predict(
                np.asarray(_interop.to_numpy(X), dtype=np.float32)))
        return wrap(self._raw_predict(X))

    def score(self, X, y):
        """R^2, per the scikit-learn regressor contract."""
        y = np.asarray(_interop.to_numpy(y), dtype=np.float64).ravel()
        pred = np.asarray(_interop.to_numpy(self.predict(X)), dtype=np.float64)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


class MacBoostClassifier(_SkClassifier, _BaseBooster, _SkBase):
    _objective = "binary"
    _estimator_type = "classifier"

    def _encode_labels(self, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("classifier needs at least 2 classes")
        if len(self.classes_) > 128:
            raise ValueError(
                f"y has {len(self.classes_)} distinct values — is it continuous? "
                "Use MacBoostRegressor for regression targets")
        return self._transform_labels(y)

    def _transform_labels(self, y):
        y = np.asarray(y).ravel()
        lookup = {c: i for i, c in enumerate(self.classes_)}
        return np.asarray([lookup[v] for v in y], dtype=np.float32)

    def _proba_np(self, X):
        raw = self._raw_predict(X).astype(np.float64)
        if raw.ndim == 2:                       # multiclass softmax
            e = np.exp(raw - raw.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        p = 1.0 / (1.0 + np.exp(-raw))
        return np.column_stack([1 - p, p])

    def predict_proba(self, X):
        return _interop.wrapper_for(X)(self._proba_np(X))

    def predict(self, X):
        idx = np.argmax(self._proba_np(X), axis=1)
        classes = self.classes_ if self.classes_ is not None else np.array([0, 1])
        out = classes[idx]
        return _interop.wrapper_for(X)(out) if out.dtype.kind in "biuf" else out

    def fold_temperature(self, T):
        """Fold temperature scaling (margin / T) into the trees."""
        T = float(T)
        if not (np.isfinite(T) and T > 0):
            raise ValueError("T must be finite and > 0")
        return self.fold(1.0 / T, 0.0)

    def calibrate(self, X, y):
        """Fit a calibration on held-out rows (not the training rows) and
        fold it in. Binary: Platt scaling, returns {"method": "platt", "A",
        "B"}. Multiclass: temperature scaling, returns {"method":
        "temperature", "T"}. Use fold() directly to apply coefficients
        fitted elsewhere, e.g. on pooled out-of-fold margins."""
        from . import calibration as _cal
        raw = np.asarray(self._raw_predict(X), dtype=np.float64)
        y = self._transform_labels(_interop.to_numpy(y))
        if raw.ndim == 1:
            A, B = _cal.fit_platt(raw, y)
            self.fold(A, B)
            return {"method": "platt", "A": A, "B": B}
        T = _cal.fit_temperature(raw, y)
        self.fold_temperature(T)
        return {"method": "temperature", "T": T}

    def score(self, X, y):
        """Accuracy, per the scikit-learn classifier contract."""
        pred = _interop.to_numpy(self.predict(X))
        return float(np.mean(pred == np.asarray(_interop.to_numpy(y)).ravel()))
