"""Tests for bonsai.estimators (BonsaiRegressor / BonsaiClassifier)."""

from __future__ import annotations

import pathlib
import pickle
import subprocess
import sys
import tempfile

import bonsai
import numpy as np
import pytest
from conftest import CH_PARAMS, TEST_CSV, TRAIN_CSV, EstimatorKwargs, load_csv

# The sklearn contract (clone, cross-validation, pickling, get/set_params) is
# the same promise for both estimators, so those tests run against each.
ESTIMATORS = [
    pytest.param(bonsai.BonsaiRegressor, id="regressor"),
    pytest.param(bonsai.BonsaiClassifier, id="classifier"),
]


def _fit_data(cls):
    """A small train set the estimator type can fit: the housing regression
    CSV, or the separable binary blobs for the classifier."""
    if cls is bonsai.BonsaiClassifier:
        return _separable_binary()
    Xtr, ytr = load_csv(TRAIN_CSV)
    return Xtr[:600], ytr[:600]


def test_mvs_sampler_fits_one_model_per_seed():
    """The mvs sampler decides each row from a counter of the seed, so a seed
    gives one model on every fit, another seed gives another, and half the
    rows still reach the all-rows accuracy bar."""
    Xtr, ytr = load_csv(TRAIN_CSV)
    Xte, yte = load_csv(TEST_CSV)

    def fit(seed):
        return bonsai.BonsaiRegressor(
            **CH_PARAMS, sampler="mvs", subsample=0.5, random_seed=seed
        ).fit(Xtr, ytr)

    first, again, other = fit(7), fit(7), fit(8)
    assert pickle.dumps(first) == pickle.dumps(again)
    assert pickle.dumps(first) != pickle.dumps(other)
    rmse = float(np.sqrt(np.mean((first.predict(Xte) - yte) ** 2)))
    assert rmse < 0.50, rmse


def test_fit_predict_rmse():
    Xtr, ytr = load_csv(TRAIN_CSV)
    Xte, yte = load_csv(TEST_CSV)
    m = bonsai.BonsaiRegressor(**CH_PARAMS).fit(Xtr, ytr)
    rmse = float(np.sqrt(np.mean((m.predict(Xte) - yte) ** 2)))
    assert rmse < 0.50, rmse  # CLI depthwise lands ~0.474


def test_interaction_constraints_list_forms_match_the_string_form():
    """The TOML list form ``["0,1", "2,3"]`` and a list of lists name the
    same groups as the string form ``"0+1,2+3"``; a list of singletons does
    not, so the list items were not re-split on their commas."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4)).astype(np.float32)
    y = (X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3]).astype(np.float32)

    def fit(groups):
        est = bonsai.BonsaiRegressor(
            n_iters=10, n_threads=1, params={"tree.interaction_constraints": groups}
        )
        return est.fit(X, y).predict(X)

    base = fit("0+1,2+3")
    np.testing.assert_array_equal(fit(["0,1", "2,3"]), base)
    np.testing.assert_array_equal(fit([[0, 1], [2, 3]]), base)
    assert not np.array_equal(fit(["0", "1", "2", "3"]), base)
    with pytest.raises(Exception, match="interaction_constraints"):
        fit(["0+9"])
    with pytest.raises(Exception, match="interaction_constraints"):
        fit(["0.5+1"])


def test_random_seed_varies_feature_fraction_draws():
    """Two fits that differ only in ``random_seed`` draw different feature
    subsets under the default ``all_rows`` sampler, and one seed refits the
    same model; the seed the estimator exposes reaches every draw."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 20)).astype(np.float32)
    y = (X[:, :5].sum(axis=1) > 0).astype(np.int64)

    def fit(seed):
        est = bonsai.BonsaiClassifier(
            n_iters=30, n_threads=1, random_seed=seed, params={"tree.feature_fraction": 0.5}
        )
        return est.fit(X, y).predict_proba(X)[:, 1]

    assert not np.array_equal(fit(1), fit(2))
    np.testing.assert_array_equal(fit(1), fit(1))


# INVARIANT: fit-holds-under-label-sorted-rows
# A classification fit over rows sorted by label grows every leaf the same
# rows grow shuffled. Float histogram cells summed over a long run of one
# class disagree across features by hundreds, and a finder that read one
# shared total took a phantom cut on an empty side at the root of every tree,
# so this matrix, the shape of issue 549's, fitted a constant in block order.
def test_label_sorted_rows_grow_the_trees_shuffled_rows_grow():
    """The class share is 30%: a gradient that is a dyadic fraction (25%
    positives, 0.25 and -0.75) sums exactly in float and never rounds."""
    rng = np.random.default_rng(1)
    n = 100_000
    cols = [rng.normal(39, 15, n).clip(7, 85).round(), rng.gamma(2.0, 600.0, n).round()]
    cols += [rng.integers(0, 6, n) for _ in range(13)]
    for _ in range(2):
        delay = rng.exponential(15.0, n)
        delay[rng.random(n) < 0.0004] = np.nan
        cols.append(delay)
    cols += [rng.integers(0, k, n) for k in (2, 2, 3, 3)]
    X = np.column_stack(cols).astype(np.float32)
    n_pos = int(0.3 * n)
    y = np.r_[np.zeros(n - n_pos), np.ones(n_pos)].astype(np.int64)
    perm = rng.permutation(n)

    def splits(Xf, yf):
        est = bonsai.BonsaiClassifier(n_iters=10, learning_rate=0.1, max_leaves=31, n_threads=4)
        return int(np.asarray(est.fit(Xf, yf).importance("split")).sum())

    shuffled = splits(X[perm], y[perm])
    assert shuffled == 10 * 30
    assert splits(X, y) == shuffled


def test_sample_weight_ones_is_identity():
    """Uniform weights of 1.0 multiply every gradient/hessian by 1 — the model
    must be identical to fitting with no weights at all."""
    Xtr, ytr = load_csv(TRAIN_CSV)
    Xte, _ = load_csv(TEST_CSV)
    base = bonsai.BonsaiRegressor(**CH_PARAMS).fit(Xtr, ytr).predict(Xte)
    ones = np.ones(len(ytr), dtype=np.float32)
    weighted = bonsai.BonsaiRegressor(**CH_PARAMS).fit(Xtr, ytr, sample_weight=ones).predict(Xte)
    np.testing.assert_array_equal(base, weighted)


def test_sample_weight_shifts_toward_upweighted_rows():
    """With uninformative features the tree can only fit the (weighted) mean,
    so heavily upweighting the high-target rows must raise predictions."""
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.random((n, 5), dtype=np.float32)  # pure noise, no signal
    y = np.concatenate([np.zeros(n // 2), np.full(n // 2, 10.0)]).astype(np.float32)
    params: EstimatorKwargs = dict(n_iters=50, learning_rate=0.1, max_depth=4)

    uniform = bonsai.BonsaiRegressor(**params).fit(X, y).predict(X).mean()
    w = np.where(y > 5, 100.0, 1.0).astype(np.float32)  # upweight the tens
    up = bonsai.BonsaiRegressor(**params).fit(X, y, sample_weight=w).predict(X).mean()

    assert uniform < 6.0  # ~weighted-uniform mean, near 5
    assert up > 9.0  # dragged toward the upweighted target of 10
    assert up > uniform + 3.0


def test_sample_weight_length_mismatch_raises():
    X = np.zeros((10, 3), dtype=np.float32)
    y = np.zeros(10, dtype=np.float32)
    with pytest.raises(Exception) as e:
        bonsai.BonsaiRegressor(n_iters=5).fit(X, y, sample_weight=np.ones(9, dtype=np.float32))
        assert "sample_weight" in str(e.value)


def _monotone_sweep_violation(objective, grower):
    """Worst downward step of a +1-constrained fit along a sweep of feature 0."""
    rng = np.random.default_rng(7)
    n, p = 2000, 4
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = (np.sin(X[:, 0]) + 0.5 * X[:, 1] * X[:, 2] + rng.standard_normal(n)).astype(np.float32)
    reg = bonsai.BonsaiRegressor(
        objective=objective,
        grower=grower,
        n_iters=60,
        learning_rate=0.1,
        max_depth=5,
        device="cpu",
        params={"tree.monotone_constraints": [1, 0, 0, 0]},
    )
    reg.fit(X, y)
    grid = np.tile(np.median(X, axis=0), (200, 1)).astype(np.float32)
    grid[:, 0] = np.linspace(np.min(X[:, 0]), np.max(X[:, 0]), 200)
    return float(np.max(-np.diff(reg.predict(grid)), initial=0.0))


@pytest.mark.parametrize("grower", ["depthwise", "leafwise"])
@pytest.mark.parametrize("objective", ["mse", "mae", "huber", "quantile"])
def test_monotone_constraint_survives_leaf_renewal(objective, grower):
    """The renewing objectives (mae, huber, quantile) replace every leaf after
    growth; the constraint must hold on the finished model, not only on the
    Newton leaves the grower fenced. mse never renews and is the control."""
    assert _monotone_sweep_violation(objective, grower) == 0.0


def test_early_stopping_stops():
    Xtr, ytr = load_csv(TRAIN_CSV)
    m = bonsai.BonsaiRegressor(n_iters=400, learning_rate=0.3, early_stopping_rounds=10).fit(
        Xtr[:-2000], ytr[:-2000], eval_set=(Xtr[-2000:], ytr[-2000:])
    )
    assert m.n_iters_ < 400


def test_early_stopping_keeps_the_best_round_when_the_budget_ends_first():
    """A round budget that ends before patience fires still returns the model
    at its best eval-set round, so the model's eval loss is ``best_score``."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(900, 4)).astype(np.float32)
    y = (X[:, 0] + 2 * rng.normal(size=900)).astype(np.float32)
    Xt, yt, Xv, yv = X[:600], y[:600], X[600:], y[600:]

    n_iters = 40
    m = bonsai.BonsaiRegressor(
        n_iters=n_iters, learning_rate=0.3, early_stopping_rounds=n_iters + 1, n_threads=2
    ).fit(Xt, yt, eval_set=(Xv, yv))

    assert 0 < m.best_iteration < n_iters - 1
    assert m.n_iters_ == m.best_iteration + 1
    assert float(np.mean((m.predict(Xv) - yv) ** 2)) == pytest.approx(m.best_score, rel=1e-5)


_EARLY_STOPPING_FIT = """
import numpy as np

import bonsai

rng = np.random.default_rng(0)
X = rng.random((2000, 4), dtype=np.float32)
y = rng.random(2000, dtype=np.float32)
model = bonsai.BonsaiRegressor(
    n_iters=200, learning_rate=0.5, early_stopping_rounds=2
).fit(X[:1500], y[:1500], eval_set=(X[1500:], y[1500:]))
assert model.n_iters_ < 200, model.n_iters_
"""


def test_fit_accepts_a_prebinned_eval_set():
    """The estimators take the same reusable validation Dataset the explicit
    layer takes, so an HP search bins the held-out rows once: same trace,
    same stopping round, and the mismatch is refused here too."""
    Xtr, ytr = load_csv(TRAIN_CSV)
    Xt, yt, Xv, yv = Xtr[:-2000], ytr[:-2000], Xtr[-2000:], ytr[-2000:]
    valid_ds = bonsai.Dataset(Xv, yv, reference=bonsai.Dataset(Xt, yt))

    params: EstimatorKwargs = dict(n_iters=200, learning_rate=0.3, early_stopping_rounds=10)
    arrays = bonsai.BonsaiRegressor(**params).fit(Xt, yt, eval_set=(Xv, yv))
    prebinned = bonsai.BonsaiRegressor(**params).fit(Xt, yt, eval_set=valid_ds)
    assert prebinned.n_iters_ == arrays.n_iters_ < 200
    assert prebinned.best_iteration == arrays.best_iteration
    np.testing.assert_array_equal(
        np.asarray(arrays.evals_result()["valid"]["mse"]),
        np.asarray(prebinned.evals_result()["valid"]["mse"]),
    )

    with pytest.raises(Exception, match="reference=train_dataset"):
        bonsai.BonsaiRegressor(n_iters=5).fit(Xt, yt, eval_set=bonsai.Dataset(Xv, yv, max_bin=31))


def test_classifier_prebinned_eval_set_labels_must_be_encoded():
    """A Dataset is built before fit sees the classes, so its labels have to
    be the encoded ids; raw labels would be scored as the wrong class and
    steer early stopping from there."""
    X, y = _three_class_data(1500)
    labels = np.array(["cat", "dog", "fox"])
    named = labels[y.astype(int)]
    Xt, Xv, named_t, named_v = X[:1000], X[1000:], named[:1000], named[1000:]

    train_ds = bonsai.Dataset(Xt, y[:1000])
    encoded = bonsai.Dataset(Xv, y[1000:], reference=train_ds)
    arrays = bonsai.BonsaiClassifier(n_iters=20).fit(Xt, named_t, eval_set=(Xv, named_v))
    prebinned = bonsai.BonsaiClassifier(n_iters=20).fit(Xt, named_t, eval_set=encoded)
    assert prebinned.evals_result() == arrays.evals_result()

    raw = bonsai.Dataset(Xv, y[1000:] + 3.0, reference=train_ds)
    with pytest.raises(ValueError, match="encoded class ids"):
        bonsai.BonsaiClassifier(n_iters=5).fit(Xt, named_t, eval_set=raw)


def test_early_stopping_fit_writes_nothing_to_stdout():
    """The native fit must not write to the process stdout. A subprocess is the
    only honest check: the C runtime's stdout is not python's, so it escapes
    capsys and contextlib.redirect_stdout alike."""
    done = subprocess.run(
        [sys.executable, "-c", _EARLY_STOPPING_FIT], capture_output=True, check=True
    )
    assert done.stdout == b""


@pytest.mark.parametrize(
    "knob,value", [("data.missing_sentinel", -999.0), ("data.missing_nan", False)]
)
def test_retired_missing_knobs_are_unknown_keys(knob, value):
    """NaN is the missing marker and nothing configures it, so both knobs are
    gone; a config that still sets one must fail rather than be ignored (the
    sentinel used to train -999 as an ordinary low value on array input)."""
    rng = np.random.default_rng(1)
    X = rng.random((200, 3), dtype=np.float32)
    y = X[:, 0].copy()
    with pytest.raises(Exception, match=knob.split(".")[1]):
        bonsai.BonsaiRegressor(n_iters=5, params={knob: value}).fit(X, y)


def test_nan_rows_train_as_missing():
    """NaN is the array path's only missing marker, unchanged: with the target
    set to the missingness itself, the learned default branch must separate the
    NaN rows from the rest."""
    rng = np.random.default_rng(3)
    n = 4000
    X = rng.random((n, 1), dtype=np.float32)
    missing = rng.random(n) < 0.5
    X[missing, 0] = np.nan
    y = missing.astype(np.float32)

    pred = bonsai.BonsaiRegressor(n_iters=60, learning_rate=0.3, max_depth=3).fit(X, y).predict(X)
    assert pred[missing].mean() > 0.9
    assert pred[~missing].mean() < 0.1


def test_bad_param_raises():
    with pytest.raises(RuntimeError) as e:
        bonsai.BonsaiRegressor(params={"tree.nope": 1}).fit(
            np.zeros((4, 2), dtype=np.float32), np.zeros(4, dtype=np.float32)
        )
        assert "nope" in str(e.value)


def test_feature_importance_agreement():
    """bonsai and lightgbm agree on California Housing for BOTH importance
    types — including their disagreement with each other: gain crowns
    MedInc (feature 0), while split-count crowns geography (lat/long,
    features 6/7), the textbook example of why gain is the better default."""
    import lightgbm as lgb

    Xtr, ytr = load_csv(TRAIN_CSV)
    m = bonsai.BonsaiRegressor(**CH_PARAMS).fit(Xtr, ytr)

    gain = m.importance("gain")
    split = m.importance("split")
    assert gain.shape == (Xtr.shape[1],)
    assert int(np.argmax(gain)) == 0, gain
    assert int(np.argmax(split)) in (6, 7), split

    fi = m.feature_importances_
    assert abs(float(fi.sum()) - 1.0) < 1e-6
    assert int(np.argmax(fi)) == 0

    lgbm = lgb.train(
        {"objective": "regression", "verbose": -1, "max_bin": 255},
        lgb.Dataset(Xtr, label=ytr),
        num_boost_round=200,
    )
    assert int(np.argmax(lgbm.feature_importance("gain"))) == 0
    assert int(np.argmax(lgbm.feature_importance("split"))) in (6, 7)


def test_pred_contribs_efficiency():
    Xtr, ytr = load_csv(TRAIN_CSV)
    m = bonsai.BonsaiRegressor(n_iters=50).fit(Xtr, ytr)
    c = m.pred_contribs(Xtr[:100])
    p = m.predict(Xtr[:100])
    assert c.shape == (100, Xtr.shape[1] + 1)
    np.testing.assert_allclose(c.sum(axis=1), p, atol=1e-3)


def test_toml_base_and_precedence():
    """Params.from_toml is the base (CLI -c); | overrides it (--set)."""
    Xtr, ytr = load_csv(TRAIN_CSV)
    with tempfile.TemporaryDirectory() as td:
        toml = pathlib.Path(td) / "cfg.toml"
        toml.write_text("[booster]\nn_iters = 7\n")

        base = bonsai.Params.from_toml(str(toml))
        m = bonsai.train(base | {"dispatch.grower_name": "depthwise"}, Xtr[:200], ytr[:200])
        assert m.n_iters == 7

        m = bonsai.train(base | {"booster.n_iters": 3}, Xtr[:200], ytr[:200])
        assert m.n_iters == 3

        # An estimator takes the file through params=, which always has the
        # final word: the file overrides kwargs (config= used to sit below
        # them; the explicit routing is the louder contract).
        r = bonsai.BonsaiRegressor(n_iters=4, params=base.to_dict()).fit(Xtr[:200], ytr[:200])
        assert r.n_iters_ == 7

    with pytest.raises(FileNotFoundError):
        bonsai.Params.from_toml("/nonexistent/cfg.toml")


def test_estimator_params_accepts_a_typed_params():
    """``params=`` takes a ``bonsai.Params`` the same way it takes a dotted
    dict: same overrides, same model bits, and the sklearn round trip
    (get_params/clone) carries the object through unchanged."""
    Xtr, ytr = load_csv(TRAIN_CSV)
    overrides = {"tree.lambda_l2": 0.5, "booster.n_iters": 30}
    typed = bonsai.Params.from_dict(overrides)

    as_dict = bonsai.BonsaiRegressor(params=overrides).fit(Xtr, ytr)
    as_params = bonsai.BonsaiRegressor(params=typed).fit(Xtr, ytr)
    np.testing.assert_array_equal(as_dict.predict(Xtr), as_params.predict(Xtr))

    est = bonsai.BonsaiRegressor(params=typed)
    assert est.get_params()["params"] is typed
    base = pytest.importorskip("sklearn.base")
    clone = base.clone

    assert clone(est).params == typed


def test_estimator_predict_family_accepts_a_dataset():
    """The predict family passes a host-built Dataset straight through to the
    native readers, equal to the array call bit for bit."""
    Xtr, ytr = load_csv(TRAIN_CSV)
    est = bonsai.BonsaiRegressor(**CH_PARAMS).fit(Xtr, ytr)
    ds = bonsai.Dataset(Xtr, ytr)
    for name in ("predict", "staged_predict", "predict_leaf", "pred_contribs"):
        np.testing.assert_array_equal(getattr(est, name)(Xtr), getattr(est, name)(ds))

    Xb, yb = _separable_binary()
    clf = bonsai.BonsaiClassifier(n_iters=20).fit(Xb, yb)
    dsb = bonsai.Dataset(Xb, yb.astype(np.float32))
    np.testing.assert_array_equal(clf.predict(Xb), clf.predict(dsb))
    np.testing.assert_array_equal(clf.predict_proba(Xb), clf.predict_proba(dsb))


def test_cuda_available_reports():
    """False on CPU-only builds; on a make python-cuda build with a device,
    a cuda_* grower must actually train."""
    assert isinstance(bonsai.cuda_available(), bool)
    if bonsai.cuda_available():
        Xtr, ytr = load_csv(TRAIN_CSV)
        m = bonsai.BonsaiRegressor(n_iters=5, grower="cuda_depthwise").fit(Xtr[:1000], ytr[:1000])
        assert m.n_iters_ == 5


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_get_set_params_round_trip(cls):
    est = cls(n_iters=17, learning_rate=0.2, max_depth=4)
    params = est.get_params()
    assert params["n_iters"] == 17
    assert params["learning_rate"] == 0.2
    assert params["max_depth"] == 4
    # only the regressor has an objective knob; the classifier derives it
    # from the number of classes at fit time
    assert ("objective" in params) == (cls is bonsai.BonsaiRegressor)

    clone_est = type(est)(**est.get_params())
    assert clone_est.get_params() == params

    est.set_params(n_iters=99)
    assert est.n_iters == 99
    assert est.get_params()["n_iters"] == 99

    with pytest.raises(ValueError, match="not_a_real_param"):
        est.set_params(not_a_real_param=1)


def test_score_r2_matches_hand_computation():
    Xtr, ytr = load_csv(TRAIN_CSV)
    Xte, yte = load_csv(TEST_CSV)
    m = bonsai.BonsaiRegressor(n_iters=50).fit(Xtr, ytr)
    pred = m.predict(Xte)

    ss_res = np.sum((yte - pred) ** 2)
    ss_tot = np.sum((yte - yte.mean()) ** 2)
    expected = 1.0 - ss_res / ss_tot

    assert abs(m.score(Xte, yte) - expected) < 1e-9


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_sklearn_clone(cls):
    sklearn_base = pytest.importorskip("sklearn.base")

    est = cls(n_iters=17, learning_rate=0.2, max_depth=4)
    cloned = sklearn_base.clone(est)
    assert cloned is not est
    assert cloned.get_params() == est.get_params()
    assert cloned._model is None


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_sklearn_cross_val_score(cls):
    model_selection = pytest.importorskip("sklearn.model_selection")

    X, y = _fit_data(cls)
    scores = model_selection.cross_val_score(cls(n_iters=20), X, y, cv=3)
    assert len(scores) == 3
    assert all(np.isfinite(scores))


def test_sklearn_grid_search_cv():
    model_selection = pytest.importorskip("sklearn.model_selection")

    Xtr, ytr = load_csv(TRAIN_CSV)
    gs = model_selection.GridSearchCV(bonsai.BonsaiRegressor(), {"n_iters": [10, 20]}, cv=2)
    gs.fit(Xtr[:400], ytr[:400])
    assert gs.best_params_["n_iters"] in (10, 20)


def test_sklearn_pipeline():
    pipeline = pytest.importorskip("sklearn.pipeline")
    preprocessing = pytest.importorskip("sklearn.preprocessing")

    Xtr, ytr = load_csv(TRAIN_CSV)
    pipe = pipeline.Pipeline(
        [
            ("sc", preprocessing.StandardScaler()),
            ("gb", bonsai.BonsaiRegressor(n_iters=20)),
        ]
    )
    pipe.fit(Xtr[:400], ytr[:400])
    pred = pipe.predict(Xtr[:400])
    assert pred.shape == (400,)
    assert np.all(np.isfinite(pred))


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_pickle_round_trip_fitted(cls):
    X, y = _fit_data(cls)
    m = cls(n_iters=20).fit(X, y)
    before = m.predict(X)

    restored = pickle.loads(pickle.dumps(m))
    after = restored.predict(X)

    assert np.array_equal(before, after)
    assert restored.n_iters_ == m.n_iters_
    if cls is bonsai.BonsaiClassifier:
        np.testing.assert_array_equal(restored.classes_, m.classes_)


def test_pickle_round_trip_carries_feature_names():
    X, y = _fit_data(bonsai.BonsaiRegressor)
    names = [f"col{i}" for i in range(X.shape[1])]
    m = bonsai.BonsaiRegressor(n_iters=20).fit(X, y, feature_names=names)

    restored = pickle.loads(pickle.dumps(m))

    np.testing.assert_array_equal(restored.feature_names_in_, m.feature_names_in_)
    assert "col0 <=" in restored.dump()


def test_pickle_round_trip_unfitted():
    m = bonsai.BonsaiRegressor(n_iters=20, max_depth=3)
    restored = pickle.loads(pickle.dumps(m))
    assert restored.get_params() == m.get_params()
    assert restored._model is None


def _separable_binary(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    logits = 3.0 * X[:, 0] - 2.0 * X[:, 1]
    y = (logits > 0).astype(np.float32)
    return X, y


def _blobs_multiclass(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [5.0, 5.0], [5.0, -5.0]], dtype=np.float32)
    labels = rng.integers(0, 3, size=n)
    X = (centers[labels] + rng.normal(scale=0.6, size=(n, 2))).astype(np.float32)
    return X, labels.astype(np.float32)


def test_classifier_binary_predict_and_proba():
    X, y = _separable_binary()
    m = bonsai.BonsaiClassifier(n_iters=50).fit(X, y)

    pred = m.predict(X)
    assert set(np.unique(pred)) <= set(m.classes_)

    proba = m.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    acc = m.score(X, y)
    assert acc > 0.9, acc


def test_classifier_non_01_labels():
    X, y01 = _separable_binary()

    # integer labels not starting at 0
    y_int = np.where(y01 == 0, 10, 20).astype(np.int64)
    m_int = bonsai.BonsaiClassifier(n_iters=50).fit(X, y_int)
    np.testing.assert_array_equal(m_int.classes_, [10, 20])
    pred_int = m_int.predict(X)
    assert set(np.unique(pred_int)) <= {10, 20}

    # string labels
    y_str = np.where(y01 == 0, "a", "b")
    m_str = bonsai.BonsaiClassifier(n_iters=50).fit(X, y_str)
    np.testing.assert_array_equal(m_str.classes_, ["a", "b"])
    pred_str = m_str.predict(X)
    assert set(np.unique(pred_str)) <= {"a", "b"}


def test_classifier_multiclass_predict_and_proba():
    X, y = _blobs_multiclass()
    m = bonsai.BonsaiClassifier(n_iters=50).fit(X, y)

    assert m.n_classes_ == 3
    pred = m.predict(X)
    assert set(np.unique(pred)) <= set(m.classes_)
    assert m.score(X, y) > 0.8

    proba = m.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()
    # argmax column maps back to the predicted label via classes_
    assert np.array_equal(m.classes_[proba.argmax(axis=1)], pred)


def _dumped_trees(text: str) -> list[list[int]]:
    """[round, class, leaf count] for every tree block of a softmax dump."""
    trees: list[list[int]] = []
    for line in text.splitlines():
        if line.startswith("tree "):
            parts = line.split()
            trees.append([int(parts[1]), int(parts[3].rstrip(":")), 0])
        elif "leaf=" in line:
            trees[-1][2] += 1
    return trees


def test_classifier_multiclass_predict_leaf_one_column_per_tree():
    """Softmax grows one tree per class per round, so the leaf matrix is
    n_iters * n_classes wide. Sizing it by n_iters alone overran the output
    buffer and corrupted the heap."""
    n_rows, n_classes, n_iters = 400, 5, 8
    rng = np.random.default_rng(0)
    y = rng.integers(0, n_classes, size=n_rows)
    X = (y[:, None] * 3.0 + rng.normal(scale=0.5, size=(n_rows, 3))).astype(np.float32)
    m = bonsai.BonsaiClassifier(n_iters=n_iters, max_depth=3).fit(X, y)

    leaves = m.predict_leaf(X)

    assert m.n_classes_ == n_classes
    assert leaves.shape == (n_rows, n_iters * n_classes)

    trees = _dumped_trees(m.dump())
    assert len(trees) == leaves.shape[1]
    for t, (round_id, class_id, n_leaves) in enumerate(trees):
        assert (round_id, class_id) == (t // n_classes, t % n_classes)
        column = leaves[:, t]
        assert column.min() >= 0
        assert len(np.unique(column)) <= n_leaves


def test_classifier_too_few_classes_raises():
    X = np.zeros((10, 3), dtype=np.float32)
    y = np.zeros(10, dtype=np.float32)
    with pytest.raises(ValueError) as e:
        bonsai.BonsaiClassifier(n_iters=5).fit(X, y)
        assert "class" in str(e.value).lower()


def test_predict_proba_rejects_regression_objective():
    Xtr, ytr = load_csv(TRAIN_CSV)
    m = bonsai.train({"booster.n_iters": "5"}, Xtr[:500], ytr[:500])
    with pytest.raises(Exception) as e:
        m.predict_proba(Xtr[:10])
        assert "classification" in str(e.value) and "mse" in str(e.value)


def test_classifier_score_zero_weights_raise():
    X, y = _three_class_data(300)
    clf = bonsai.BonsaiClassifier(n_iters=5).fit(X, y)
    with pytest.raises(ValueError) as e:
        clf.score(X, y, sample_weight=np.zeros(len(y), dtype=np.float32))
        assert "zero" in str(e.value)


def _three_class_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 6), dtype=np.float32)
    y = np.digitize(X[:, 0] + 0.3 * rng.random(n), [0.45, 0.85]).astype(np.float32)
    return X, y


def test_multiclass_sample_weight_applied():
    """The softmax booster must scale grad/hess by sample_weight (it silently
    ignored it before): upweighting one class shifts probability mass toward
    it, and all-ones weights stay bit-identical to no weights."""
    X, y = _three_class_data()
    params: EstimatorKwargs = dict(n_iters=30, learning_rate=0.1, max_depth=4)

    base = bonsai.BonsaiClassifier(**params).fit(X, y)
    ones = bonsai.BonsaiClassifier(**params).fit(
        X, y, sample_weight=np.ones(len(y), dtype=np.float32)
    )
    np.testing.assert_array_equal(base.predict_proba(X), ones.predict_proba(X))

    w = np.where(y == 0, 20.0, 1.0).astype(np.float32)
    up = bonsai.BonsaiClassifier(**params).fit(X, y, sample_weight=w)
    p_base = base.predict_proba(X)[:, 0].mean()
    p_up = up.predict_proba(X)[:, 0].mean()
    assert p_up > p_base + 0.05, (p_base, p_up)


def test_classifier_from_file_restores_class_metadata():
    """from_file used to crash predict/predict_proba (classes_/n_classes_ were
    only set by fit). It now restores them as encoded ids 0..K-1."""
    X, y = _three_class_data()
    for labels in (y, (y * 3 + 1)):  # encoded ids differ from raw labels
        m = bonsai.BonsaiClassifier(n_iters=10).fit(X, labels)
        with tempfile.TemporaryDirectory() as td:
            path = str(pathlib.Path(td) / "clf.msgpack")
            m.save(path)
            restored = bonsai.BonsaiClassifier.from_file(path)
        assert restored.n_classes_ == 3
        assert np.array_equal(restored.classes_, np.arange(3))
        # same decisions, in encoded-id space
        expected = np.searchsorted(m.classes_, m.predict(X))
        assert np.array_equal(restored.predict(X), expected)
        assert restored.predict_proba(X).shape == (len(X), 3)

    # binary round-trips too
    yb = (y > 0).astype(np.float32)
    m = bonsai.BonsaiClassifier(n_iters=10).fit(X, yb)
    with tempfile.TemporaryDirectory() as td:
        path = str(pathlib.Path(td) / "clf.msgpack")
        m.save(path)
        restored = bonsai.BonsaiClassifier.from_file(path)
    assert restored.n_classes_ == 2
    assert np.array_equal(restored.predict(X), m.predict(X).astype(np.int64))

    # a regression model is not a classifier: refuse rather than mislabel
    Xr, yr = load_csv(TRAIN_CSV)
    with tempfile.TemporaryDirectory() as td:
        path = str(pathlib.Path(td) / "reg.msgpack")
        bonsai.BonsaiRegressor(n_iters=5).fit(Xr[:500], yr[:500]).save(path)
        with pytest.raises(ValueError) as e:
            bonsai.BonsaiClassifier.from_file(path)
            assert "objective" in str(e.value)


def test_classifier_eval_set_unseen_label_raises():
    """Labels the training fold never saw cannot be encoded; silently
    mis-encoding them corrupted the eval metric and early stopping."""
    X, y = _three_class_data()
    Xv, yv = X[:200].copy(), y[:200].copy()
    for bad_label in (5.0, 0.5, -3.0):  # out of range and in-between
        yv_bad = yv.copy()
        yv_bad[:10] = bad_label
        with pytest.raises(ValueError) as e:
            bonsai.BonsaiClassifier(n_iters=5).fit(X, y, eval_set=(Xv, yv_bad))
            assert "eval_set" in str(e.value)
    # a valid eval_set still works
    bonsai.BonsaiClassifier(n_iters=5).fit(X, y, eval_set=(Xv, yv))


def test_model_n_classes_semantics():
    """n_classes is 0 unless the model is softmax; the config-struct default
    of 3 must never leak out of a regression or binary model."""
    X, y = _three_class_data(500)
    m3 = bonsai.BonsaiClassifier(n_iters=3).fit(X, y)._model
    assert m3 is not None
    assert m3.objective_name == "softmax" and m3.n_classes == 3
    yb = (y > 0).astype(np.float32)
    mb = bonsai.BonsaiClassifier(n_iters=3).fit(X, yb)._model
    assert mb is not None
    assert mb.objective_name == "logloss" and mb.n_classes == 0
    mr = bonsai.train({"booster.n_iters": "3"}, X, y)
    assert mr.objective_name == "mse" and mr.n_classes == 0


def test_classifier_nan_labels_raise():
    X, y = _three_class_data()
    y = y.copy()
    y[0] = np.nan
    with pytest.raises(ValueError) as e:
        bonsai.BonsaiClassifier(n_iters=5).fit(X, y)
        assert "NaN" in str(e.value)


def test_eval_set_of_the_wrong_width_is_refused():
    """A narrow eval_set X would send the per-round eval out of bounds."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((200, 8)).astype(np.float32)
    y = rng.standard_normal(200).astype(np.float32)
    with pytest.raises(ValueError, match="columns must match"):
        bonsai.BonsaiRegressor(n_iters=3).fit(x, y, eval_set=(x[:, :7].copy(), y))


def test_warm_start_refuses_a_width_mismatch(tmp_path):
    """A warm start reuses the model's cuts, so X must match its width."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((200, 8)).astype(np.float32)
    y = rng.standard_normal(200).astype(np.float32)
    path = str(tmp_path / "m.bonsai")
    bonsai.BonsaiRegressor(n_iters=2).fit(x, y).save(path)
    with pytest.raises(ValueError, match="columns must match"):
        bonsai.BonsaiRegressor(n_iters=2).fit(x[:, :7].copy(), y, init_model=path)


def test_zero_round_multiclass_round_trips(tmp_path):
    """A zero-round classifier saves empty init_scores; loading must accept it."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((60, 4)).astype(np.float32)
    y = rng.integers(0, 3, 60)
    m = bonsai.BonsaiClassifier(n_iters=0).fit(x, y)
    again = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m.predict(x), again.predict(x))


def test_warm_start_inherits_the_loaded_objective(tmp_path):
    """Continuing a classifier without restating params keeps its objective."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal((120, 5)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    path = str(tmp_path / "logi.bonsai")
    first = bonsai.train({"dispatch.objective_name": "logloss", "booster.n_iters": 4}, x, y)
    first.save(path)

    again = bonsai.train({"booster.n_iters": 2}, x, y, init_model=path)
    preds = again.predict(x)
    assert np.min(preds) >= 0.0 and np.max(preds) <= 1.0
    again.save(str(tmp_path / "logi2.bonsai"))


def test_warm_start_refuses_a_disagreeing_objective(tmp_path):
    rng = np.random.default_rng(12)
    x = rng.standard_normal((60, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    path = str(tmp_path / "logi.bonsai")
    bonsai.train({"dispatch.objective_name": "logloss", "booster.n_iters": 2}, x, y).save(path)

    with pytest.raises(ValueError, match="warm start continues"):
        bonsai.train(
            {"dispatch.objective_name": "mse", "booster.n_iters": 2},
            x,
            y,
            init_model=path,
        )


def test_default_estimator_warm_starts_a_depthwise_model(tmp_path):
    """A default-constructed estimator inherits the loaded model's dispatch."""
    rng = np.random.default_rng(13)
    x = rng.standard_normal((200, 4)).astype(np.float32)
    y = (x[:, 0] * 2).astype(np.float32)
    path = str(tmp_path / "m.bonsai")
    bonsai.train({"booster.n_iters": 5}, x, y).save(path)

    est = bonsai.BonsaiRegressor(n_iters=3).fit(x, y, init_model=path)
    assert est.n_iters_ == 8


def _off_default_regressor(n_iters):
    """A regressor whose learning rate, tree shape, and seed all sit off
    their defaults."""
    return bonsai.BonsaiRegressor(
        n_iters=n_iters, learning_rate=0.2, max_depth=4, max_leaves=9, random_seed=7
    )


def _saved_off_default_model(tmp_path):
    """The path of a saved ``_off_default_regressor`` fit, with its data."""
    rng = np.random.default_rng(21)
    x = rng.standard_normal((400, 5)).astype(np.float32)
    y = (x[:, 0] * 2 + x[:, 1]).astype(np.float32)
    path = str(tmp_path / "off_default.bonsai")
    _off_default_regressor(n_iters=5).fit(x, y).save(path)
    return path, x, y


def _model_keys(model):
    """The resolved config of ``model`` without the keys a fit owns."""
    fit_owned = ("booster.n_iters", "booster.early_stopping_rounds", "booster.log_intervals")
    resolved = bonsai.Params.from_model(model).to_dict()
    return {
        key: value
        for key, value in resolved.items()
        if key not in fit_owned and not key.startswith(("data.", "metrics.", "parallel."))
    }


def test_warm_start_inherits_every_model_argument_left_at_its_default(tmp_path):
    """A continuation run by a default estimator keeps the model's own
    learning rate, tree shape, and seed, and its config says so."""
    path, x, y = _saved_off_default_model(tmp_path)

    inherited = bonsai.BonsaiRegressor(n_iters=3).fit(x, y, init_model=path)
    restated = _off_default_regressor(n_iters=3).fit(x, y, init_model=path)

    assert _model_keys(inherited._model) == _model_keys(bonsai.load(path))
    np.testing.assert_array_equal(inherited.predict(x), restated.predict(x))


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        ({"learning_rate": 0.3}, r"booster\.learning_rate=0\.3 disagrees with the model's 0\.2"),
        ({"max_depth": 3}, r"tree\.max_depth=3 disagrees with the model's 4"),
        ({"random_seed": 1}, r"booster\.random_seed=1 disagrees with the model's 7"),
        ({"params": {"tree.lambda_l2": 3.0}}, r"tree\.lambda_l2=3 disagrees with the model's 1"),
        ({"params": {"tree.feature_fraction": 0.5}}, r"tree\.feature_fraction=0\.5 disagrees"),
        ({"params": {"booster.dart_drop_rate": 0.1}}, r"booster\.dart_drop_rate=0\.1 disagrees"),
    ],
)
def test_warm_start_refuses_a_model_argument_that_disagrees(tmp_path, arguments, refusal):
    path, x, y = _saved_off_default_model(tmp_path)
    with pytest.raises(ValueError, match=refusal):
        bonsai.BonsaiRegressor(n_iters=3, **arguments).fit(x, y, init_model=path)


@pytest.mark.parametrize(
    ("pairs", "refusal"),
    [
        ({"booster.learning_rate": 0.001}, r"booster\.learning_rate=0\.001 disagrees"),
        ({"tree.max_depth": 6}, r"tree\.max_depth=6 disagrees with the model's 4"),
        ({"tree.min_data_in_leaf": 5}, r"tree\.min_data_in_leaf=5 disagrees with the model's 20"),
        ({"bin_mapper.max_bin": 63}, r"bin_mapper\.max_bin=63 disagrees with the model's 255"),
    ],
)
def test_train_warm_start_refuses_a_stated_key_that_disagrees(tmp_path, pairs, refusal):
    """Every key outside the fit's own is the model's, whatever its section,
    and a stated default is still stated."""
    path, x, y = _saved_off_default_model(tmp_path)
    with pytest.raises(ValueError, match=refusal):
        bonsai.train({"booster.n_iters": 2, **pairs}, x, y, init_model=path)


def test_train_warm_start_reports_the_models_config(tmp_path):
    path, x, y = _saved_off_default_model(tmp_path)
    again = bonsai.train({"booster.n_iters": 2}, x, y, init_model=path)
    assert _model_keys(again) == _model_keys(bonsai.load(path))


def test_warm_start_predictions_survive_pickle_and_reload(tmp_path):
    """The learning rate is applied at predict from the saved config, so a
    continued model has to save the rate its trees were grown under."""
    path, x, y = _saved_off_default_model(tmp_path)
    est = bonsai.BonsaiRegressor(n_iters=3).fit(x, y, init_model=path)
    expected = est.predict(x)

    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).predict(x), expected)
    saved = str(tmp_path / "continued.bonsai")
    est.save(saved)
    np.testing.assert_array_equal(bonsai.load(saved).predict(x), expected)


def test_empty_int_list_params_round_trip():
    """An empty list for a vector<int> key crosses the params wire format."""
    rng = np.random.default_rng(14)
    x = rng.standard_normal((60, 3)).astype(np.float32)
    y = x[:, 0].copy()
    m = bonsai.train(
        {"data.ignore_columns": [], "tree.monotone_constraints": [], "booster.n_iters": 1},
        x,
        y,
    )
    assert m.predict(x).shape == (60,)


def test_train_refuses_labels_outside_the_objective_domain():
    """logloss and softmax refuse labels their gradients cannot represent."""
    rng = np.random.default_rng(15)
    x = rng.standard_normal((60, 3)).astype(np.float32)
    y3 = rng.integers(0, 3, 60).astype(np.float32)

    with pytest.raises(ValueError, match="logloss labels"):
        bonsai.train({"dispatch.objective_name": "logloss", "booster.n_iters": 1}, x, y3)
    with pytest.raises(ValueError, match="softmax labels"):
        bonsai.train(
            {"dispatch.objective_name": "softmax", "objective.n_classes": 2, "booster.n_iters": 1},
            x,
            y3,
        )


def test_model_pickles_like_its_saved_file(tmp_path):
    """A pickled Model restores identically to save/load."""
    rng = np.random.default_rng(16)
    x = rng.standard_normal((80, 4)).astype(np.float32)
    y = (x[:, 0] * 2).astype(np.float32)
    m = bonsai.train({"booster.n_iters": 4}, x, y)
    again = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m.predict(x), again.predict(x))
    assert again.n_iters == m.n_iters
    assert again.config_toml == m.config_toml


def test_classifier_refuses_nan_in_object_labels():
    X, y = _three_class_data()
    labels = y.astype(int).astype(object)
    labels[:3] = np.nan
    with pytest.raises(ValueError, match="Input y contains NaN"):
        bonsai.BonsaiClassifier(n_iters=1).fit(X, labels)


def test_classifier_refuses_a_continuous_target():
    X, y = _three_class_data()
    for target in (y + 0.25, np.where(y == 0, np.inf, y)):
        with pytest.raises(ValueError, match="Unknown label type: continuous"):
            bonsai.BonsaiClassifier(n_iters=1).fit(X, target)
    assert bonsai.BonsaiClassifier(n_iters=1).fit(X, y.astype(np.float64)).n_classes_ == 3


def test_nullable_pandas_columns_read_missing_cells_as_nan():
    """A frame mixing a nullable Int64 column holding pd.NA with a float column
    converts through an object array, where pd.NA has no float value."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(17)
    n = 120
    a = rng.integers(0, 5, n).astype(np.float64)
    a[::7] = np.nan
    b = rng.standard_normal(n)
    y = np.nan_to_num(a) + b
    nullable = pd.DataFrame(
        {"a": pd.array([pd.NA if np.isnan(v) else int(v) for v in a], dtype="Int64"), "b": b}
    )
    spelled = pd.DataFrame({"a": a, "b": b})
    want = bonsai.BonsaiRegressor(n_iters=5).fit(spelled, y).predict(spelled)
    got = bonsai.BonsaiRegressor(n_iters=5).fit(nullable, y).predict(nullable)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "key,names,objective",
    [
        ("metrics.fit", ["no_such_metric"], "mse"),
        ("metrics.eval", ["no_such_metric"], "mse"),
        ("metrics.fit", ["auc"], "mse"),
    ],
)
def test_train_refuses_a_metric_the_task_cannot_report(key, names, objective):
    """bonsai.train resolves metric names against the registry the CLI uses,
    so an unknown or task-mismatched name is refused instead of stored."""
    rng = np.random.default_rng(18)
    x = rng.standard_normal((60, 3)).astype(np.float32)
    y = x[:, 0].astype(np.float32)
    with pytest.raises(ValueError, match=key):
        bonsai.train({"dispatch.objective_name": objective, "booster.n_iters": 1, key: names}, x, y)


def test_train_accepts_built_in_metric_names():
    rng = np.random.default_rng(19)
    x = rng.standard_normal((60, 3)).astype(np.float32)
    y = x[:, 0].astype(np.float32)
    m = bonsai.train(
        {"booster.n_iters": 1, "metrics.fit": ["rmse", "mae"], "metrics.eval": ["r2"]}, x, y
    )
    assert m.n_iters == 1


def test_logloss_on_one_class_keeps_a_finite_margin():
    """A training set with no positives (a rare-event fold) gets a clamped base
    rate, so its predictions and contributions stay finite."""
    rng = np.random.default_rng(20)
    x = rng.standard_normal((80, 3)).astype(np.float32)
    y = np.zeros(80, dtype=np.float32)
    m = bonsai.train({"dispatch.objective_name": "logloss", "booster.n_iters": 3}, x, y)
    assert np.isfinite(np.asarray(m.pred_contribs(x))).all()
    proba = np.asarray(m.predict(x))
    assert ((proba > 0.0) & (proba < 0.5)).all()


def test_dump_prints_thresholds_that_route_like_the_model():
    """A feature on a 1e-7 scale dumped as 0.000000 under six fixed decimals,
    so the printed split sent rows elsewhere than the tree did."""
    rng = np.random.default_rng(21)
    x = (rng.standard_normal((500, 1)) * 1e-7).astype(np.float32)
    y = (x[:, 0] > 2e-8).astype(np.float32)
    m = bonsai.train({"booster.n_iters": 1, "tree.max_depth": 1, "tree.min_data_in_leaf": 1}, x, y)
    root, left = m.dump().splitlines()[1:3]
    threshold = float(root.split(" <= ")[1].split()[0])
    left_cover = int(left.split("cover=")[1])
    assert threshold != 0.0
    assert int((x[:, 0] <= threshold).sum()) == left_cover


_SAVE_UNDER_A_FILE_SIZE_LIMIT = """
import resource
import signal
import sys

import numpy as np

import bonsai

rng = np.random.default_rng(0)
x = rng.standard_normal((500, 4)).astype(np.float32)
m = bonsai.train({"booster.n_iters": 20}, x, x[:, 0].copy())
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, resource.RLIM_INFINITY))
try:
    m.save(sys.argv[1])
except RuntimeError as e:
    assert sys.argv[1] in str(e), e
    sys.exit(0)
sys.exit("save reported success on a truncated file")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_FSIZE is POSIX")
def test_save_raises_when_the_bytes_cannot_all_be_written(tmp_path):
    """A full disk or quota (a 4 KiB file-size limit here) must fail the save,
    not leave a truncated file that only load discovers."""
    done = subprocess.run(
        [sys.executable, "-c", _SAVE_UNDER_A_FILE_SIZE_LIMIT, str(tmp_path / "m.bonsai")],
        capture_output=True,
    )
    assert done.returncode == 0, done.stderr.decode()
