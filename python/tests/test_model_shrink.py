"""Model shrinkage through the Python surface: the fit driver, early stopping, and reload."""

from __future__ import annotations

import pickle

import bonsai
import numpy as np
import pytest

SHRINK = {"booster.model_shrink_rate": 0.5}
MIRROR = {"booster.model_shrink_rate": 0.5, "booster.model_shrink_init": True}
DECREASING = {"booster.model_shrink_rate": 0.3, "booster.model_shrink_mode": "decreasing"}

requires_cuda = pytest.mark.skipif(
    not bonsai.cuda_available(), reason="no CUDA build or no visible device"
)


def _data(n=1600, p=6, offset=0.0, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p)).astype(np.float32)
    y = offset + 2.0 * x[:, 0] + np.sin(3.0 * x[:, 1]) + 0.3 * rng.standard_normal(n)
    half = n // 2
    return x[:half], y[:half].astype(np.float32), x[half:], y[half:].astype(np.float32)


def _mse(y, pred):
    return float(np.mean((y.astype(np.float64) - pred.astype(np.float64)) ** 2))


def _regressor(params, **kwargs):
    kwargs.setdefault("n_iters", 40)
    kwargs.setdefault("learning_rate", 0.2)
    kwargs.setdefault("max_depth", 3)
    return bonsai.BonsaiRegressor(params=params, **kwargs)


@pytest.mark.parametrize("params", [SHRINK, MIRROR, DECREASING])
def test_eval_history_is_the_loss_of_the_model_cut_at_each_round(params):
    """The stored validation scores and a cut model's predictions give one loss per round."""
    xt, yt, xv, yv = _data()
    est = _regressor(params).fit(xt, yt, eval_set=(xv, yv))
    history = est.evals_result()["valid"]["mse"]
    assert len(history) == est.n_iters_ == 40
    for n in (1, 2, 7, 23, 40):
        cut = _mse(yv, est.predict(xv, num_iteration=n))
        assert cut == pytest.approx(history[n - 1], rel=1e-4)


@pytest.mark.parametrize("params", [SHRINK, MIRROR])
def test_early_stopping_keeps_the_round_a_cut_model_scores_best(params):
    """Early stopping on stored scores picks the round re-prediction would pick."""
    xt, yt, xv, yv = _data()
    whole = _regressor(params, n_iters=80).fit(xt, yt, eval_set=(xv, yv))
    by_cut = [_mse(yv, whole.predict(xv, num_iteration=n)) for n in range(1, 81)]

    stopped = _regressor(params, n_iters=80, early_stopping_rounds=80)
    stopped.fit(xt, yt, eval_set=(xv, yv))
    assert stopped.best_iteration == int(np.argmin(by_cut))
    assert stopped.n_iters_ == stopped.best_iteration + 1
    np.testing.assert_allclose(
        stopped.predict(xv),
        whole.predict(xv, num_iteration=stopped.n_iters_),
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.parametrize("params", [SHRINK, MIRROR, DECREASING])
def test_a_shrunk_model_survives_pickle(params):
    """A reloaded model predicts the same bits, whole and cut."""
    xt, yt, xv, _ = _data(offset=5.0)
    est = _regressor(params).fit(xt, yt)
    again = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(est.predict(xv), again.predict(xv))
    np.testing.assert_array_equal(
        est.predict(xv, num_iteration=9), again.predict(xv, num_iteration=9)
    )


def test_staged_predictions_are_the_cut_models():
    """Stage k of a shrunk model is predict(num_iteration=k + 1)."""
    xt, yt, xv, _ = _data()
    est = _regressor(SHRINK, n_iters=12).fit(xt, yt)
    staged = list(est.staged_predict(xv))
    assert len(staged) == 12
    for k in (0, 5, 11):
        np.testing.assert_array_equal(staged[k], est.predict(xv, num_iteration=k + 1))


def test_a_rate_of_zero_is_the_plain_fit():
    """Naming the default rate changes no prediction bit."""
    xt, yt, xv, _ = _data()
    plain = _regressor({}).fit(xt, yt)
    named = _regressor({"booster.model_shrink_rate": 0.0}).fit(xt, yt)
    np.testing.assert_array_equal(plain.predict(xv), named.predict(xv))
    shrunk = _regressor(SHRINK).fit(xt, yt)
    assert not np.array_equal(plain.predict(xv), shrunk.predict(xv))


def test_a_shrunk_initial_score_loses_an_uncentered_target():
    """The default keeps a far-from-zero target; shrinking the initial score does not."""
    xt, yt, xv, yv = _data(offset=500.0)
    spread = float(np.var(yv))
    kept = _regressor({"booster.model_shrink_rate": 0.25}).fit(xt, yt)
    lost = _regressor({"booster.model_shrink_rate": 0.25, "booster.model_shrink_init": True}).fit(
        xt, yt
    )
    assert _mse(yv, kept.predict(xv)) < spread
    assert _mse(yv, lost.predict(xv)) > 100.0 * spread


def test_a_k_target_fit_shrinks_every_target():
    """A cut K-target model is the fit of that many rounds."""
    xt, yt, xv, _ = _data()
    block = np.column_stack([yt, -yt + xt[:, 2], xt[:, 3] * 2.0]).astype(np.float32)
    whole = _regressor(SHRINK, n_iters=10).fit(xt, block)
    short = _regressor(SHRINK, n_iters=4).fit(xt, block)
    assert whole.predict(xv).shape == (len(xv), 3)
    np.testing.assert_allclose(
        whole.predict(xv, num_iteration=4), short.predict(xv), rtol=2e-5, atol=2e-5
    )


def test_a_saved_shrunk_model_continues(tmp_path):
    """init_model resumes the record, so two halves land on the unbroken fit."""
    xt, yt, xv, _ = _data()
    path = str(tmp_path / "half.bonsai")
    _regressor(SHRINK, n_iters=6).fit(xt, yt).save(path)
    resumed = _regressor(SHRINK, n_iters=6).fit(xt, yt, init_model=path)
    unbroken = _regressor(SHRINK, n_iters=12).fit(xt, yt)
    assert resumed.n_iters_ == 12
    np.testing.assert_allclose(resumed.predict(xv), unbroken.predict(xv), rtol=1e-4, atol=1e-4)


def test_a_plain_model_does_not_continue_under_shrinkage(tmp_path):
    """A continuation that names a different rate than the model's is refused."""
    xt, yt, _, _ = _data()
    path = str(tmp_path / "plain.bonsai")
    _regressor({}, n_iters=3).fit(xt, yt).save(path)
    with pytest.raises((ValueError, RuntimeError), match="model_shrink_rate"):
        _regressor(SHRINK, n_iters=3).fit(xt, yt, init_model=path)


def test_a_cut_the_stored_leaves_no_longer_hold_is_refused():
    """A cut that has faded past 2^64 raises; a nearer one is still the fit of its rounds."""
    xt, yt, xv, _ = _data()
    halving = {"booster.model_shrink_rate": 2.5}
    est = _regressor(halving, n_iters=100).fit(xt, yt)
    assert np.all(np.isfinite(est.predict(xv)))
    np.testing.assert_allclose(
        est.predict(xv, num_iteration=60),
        _regressor(halving, n_iters=60).fit(xt, yt).predict(xv),
        rtol=2e-5,
        atol=2e-5,
    )
    with pytest.raises(ValueError, match="faded past"):
        est.predict(xv, num_iteration=10)
    with pytest.raises(ValueError, match="faded past"):
        list(est.staged_predict(xv))


def test_a_fit_that_fades_past_the_record_is_refused_before_it_starts():
    xt, yt, _, _ = _data(n=200)
    halving = {"booster.model_shrink_rate": 2.5}
    with pytest.raises((ValueError, RuntimeError), match="fade below"):
        _regressor(halving, n_iters=1200).fit(xt, yt)
    with pytest.raises((ValueError, RuntimeError), match="early_stopping_rounds"):
        _regressor(halving, n_iters=400, early_stopping_rounds=150).fit(xt, yt, eval_set=(xt, yt))
    kept = _regressor(halving, n_iters=400, early_stopping_rounds=20).fit(xt, yt, eval_set=(xt, yt))
    assert np.all(np.isfinite(kept.predict(xt)))


@pytest.mark.parametrize(
    ("params", "word"),
    [
        ({"booster.model_shrink_rate": 0.5, "booster.model_shrink_mode": "linear"}, "mode"),
        ({"booster.model_shrink_rate": 6.0}, "learning_rate"),
        ({"booster.model_shrink_rate": 1.0, "booster.model_shrink_mode": "decreasing"}, "under 1"),
        ({"booster.model_shrink_rate": 0.5, "booster.dart_drop_rate": 0.1}, "dart_drop_rate"),
        ({"booster.model_shrink_rate": -0.1}, "model_shrink_rate"),
    ],
)
def test_a_setting_no_fit_can_honor_is_refused(params, word):
    """Unknown modes, factors that are not positive, negative rates and DART all raise."""
    xt, yt, _, _ = _data(n=200)
    with pytest.raises((ValueError, RuntimeError), match=word):
        _regressor(params, n_iters=2).fit(xt, yt)


@requires_cuda
@pytest.mark.parametrize("grower", ["depthwise", "levelwise", "leafwise"])
@pytest.mark.parametrize("params", [SHRINK, MIRROR])
def test_a_device_fit_agrees_with_the_host_fit(grower, params):
    """Host and device fits at a nonzero rate land on the same held-out loss."""
    xt, yt, xv, yv = _data(n=16000)
    host = _regressor(params, grower=grower).fit(xt, yt)
    device = _regressor(params, grower=grower, device="cuda").fit(xt, yt)
    assert _mse(yv, device.predict(xv)) == pytest.approx(_mse(yv, host.predict(xv)), rel=5e-3)
    plain = _regressor({}, grower=grower, device="cuda").fit(xt, yt)
    assert not np.allclose(plain.predict(xv), device.predict(xv), atol=1e-3)


@requires_cuda
@pytest.mark.parametrize("grower", ["depthwise", "levelwise"])
@pytest.mark.parametrize("params", [SHRINK, MIRROR])
def test_a_device_fit_stops_on_the_round_its_cut_model_scores_best(grower, params):
    """The device validation plane shrinks with the training scores."""
    xt, yt, xv, yv = _data(n=16000)
    est = _regressor(params, n_iters=60, grower=grower, device="cuda", early_stopping_rounds=60)
    est.fit(xt, yt, eval_set=(xv, yv))
    history = est.evals_result()["valid"]["mse"]
    assert est.best_iteration == int(np.argmin(history))
    assert est.n_iters_ == est.best_iteration + 1
    for n in sorted({1, 2, est.n_iters_ // 2 + 1, est.n_iters_}):
        cut = _mse(yv, est.predict(xv, num_iteration=n))
        assert cut == pytest.approx(history[n - 1], rel=1e-4)


@requires_cuda
@pytest.mark.parametrize("params", [SHRINK, MIRROR])
def test_a_device_dataset_predicts_a_shrunk_model_whole_and_cut(params):
    """The device plan serves the whole model; a cut one takes the host walk."""
    xt, yt, _, _ = _data(n=16000)
    train = bonsai.Dataset(xt, yt, device="cuda")
    pairs = {
        "dispatch.grower_name": "cuda_depthwise",
        "booster.n_iters": 12,
        "booster.learning_rate": 0.2,
        "tree.max_depth": 3,
        **params,
    }
    model = bonsai.train(pairs, train)
    whole = np.asarray(model.predict(train))
    np.testing.assert_allclose(whole, np.asarray(model.predict(xt)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(model.predict(train, num_iteration=5)),
        np.asarray(model.predict(xt, num_iteration=5)),
        rtol=1e-5,
        atol=1e-5,
    )
    contribs = np.asarray(model.pred_contribs(train))
    np.testing.assert_allclose(contribs.sum(axis=1), whole, rtol=1e-4, atol=1e-4)
