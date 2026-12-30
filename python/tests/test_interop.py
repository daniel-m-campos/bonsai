"""Tests for bonsai.interop (the cross-library parameter mapping)."""

from __future__ import annotations

import bonsai
import numpy as np
import pytest
from bonsai import interop
from bonsai.params import Params

LEAFWISE = {"dispatch.grower_name": "leafwise"}
LEVELWISE = {"dispatch.grower_name": "levelwise"}

# from_xgboost =====================================================================================


def test_from_xgboost_translates_the_canonical_call():
    out = interop.from_xgboost(
        {
            "n_estimators": 80,
            "learning_rate": 0.1,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1.0,
            "gamma": 0.0,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "random_state": 0,
            "n_jobs": 2,
            "early_stopping_rounds": 10,
        }
    ).to_dict()
    assert out == {
        "booster.n_iters": 80,
        "booster.learning_rate": 0.1,
        "tree.max_depth": 4,
        "sampler.subsample": 0.8,
        "dispatch.sampler_name": "bernoulli",
        "tree.feature_fraction": 0.8,
        "tree.min_child_hess": 1.0,
        "tree.min_gain_to_split": 0.0,
        "tree.lambda_l2": 1.0,
        "dispatch.objective_name": "mse",
        "booster.random_seed": 0,
        "parallel.n_threads": 2,
        "booster.early_stopping_rounds": 10,
    }


def test_from_xgboost_params_train_a_model(toy_train):
    Xtr, ytr = toy_train
    p = interop.from_xgboost({"n_estimators": 7, "max_depth": 3})
    assert bonsai.train(p, Xtr, ytr).n_iters == 7


def test_from_xgboost_strict_names_every_unmappable_key():
    with pytest.raises(ValueError) as excinfo:
        interop.from_xgboost({"colsample_bylevel": 0.5, "max_cat_to_onehot": 4})
    message = str(excinfo.value)
    assert "colsample_bylevel" in message and "max_cat_to_onehot" in message


def test_from_xgboost_lenient_drops_unmappable_keys():
    p = interop.from_xgboost({"colsample_bylevel": 0.5, "max_depth": 4}, strict=False)
    assert p.to_dict() == {"tree.max_depth": 4}


def test_from_xgboost_drops_recognized_non_knobs():
    assert interop.from_xgboost({"tree_method": "hist", "device": "cuda"}) == Params()


def test_from_xgboost_rejects_an_unknown_objective():
    with pytest.raises(ValueError, match="objective"):
        interop.from_xgboost({"objective": "rank:pairwise"})


def test_from_xgboost_leaves_a_none_value_unset():
    out = interop.from_xgboost(
        {"grow_policy": None, "objective": None, "colsample_bylevel": None, "max_depth": 4}
    )
    assert out.to_dict() == {"tree.max_depth": 4}


def test_from_lightgbm_leaves_a_none_objective_unset():
    assert "dispatch.objective_name" not in interop.from_lightgbm({"objective": None}).to_dict()


def test_from_xgboost_grows_leafwise_under_a_leaf_cap():
    out = interop.from_xgboost({"grow_policy": "depthwise", "max_depth": 6, "max_leaves": 8})
    assert out.to_dict() == {**LEAFWISE, "tree.max_depth": 6, "tree.max_leaves": 8}


def test_from_xgboost_leaves_the_no_cap_leaf_count_unset():
    assert interop.from_xgboost({"max_leaves": 0}) == Params()


def test_from_xgboost_carries_the_no_cap_leaf_count_under_lossguide():
    out = interop.from_xgboost({"grow_policy": "lossguide", "max_leaves": 0})
    assert out.to_dict() == {**LEAFWISE, "tree.max_leaves": 0}


def test_from_xgboost_reports_a_class_count_without_a_multiclass_objective():
    with pytest.raises(ValueError, match="num_class"):
        interop.from_xgboost({"objective": "reg:squarederror", "num_class": 3})


def test_from_xgboost_reads_the_drop_rate_under_dart_only():
    dart = interop.from_xgboost({"booster": "dart", "rate_drop": 0.2}).to_dict()
    assert dart == {"booster.dart_drop_rate": 0.2}
    assert interop.from_xgboost({"booster": "gbtree", "rate_drop": 0.2}) == Params()
    with pytest.raises(ValueError, match=r"booster value 'gblinear'.*accepted values"):
        interop.from_xgboost({"booster": "gblinear"}, strict=False)


def test_from_xgboost_accepts_the_booster_api_aliases():
    assert interop.from_xgboost({"eta": 0.1, "lambda": 2.0}).to_dict() == {
        "booster.learning_rate": 0.1,
        "tree.lambda_l2": 2.0,
    }


# from_lightgbm ====================================================================================


def test_from_lightgbm_maps_uncapped_depth_to_the_leaf_budget():
    out = interop.from_lightgbm({"max_depth": -1, "num_leaves": 63}).to_dict()
    assert out["tree.max_depth"] == interop.UNCAPPED_DEPTH
    assert out["tree.max_leaves"] == 63


def test_from_lightgbm_keeps_a_positive_depth_cap():
    assert interop.from_lightgbm({"max_depth": 8}).to_dict()["tree.max_depth"] == 8


@pytest.mark.parametrize(
    ("translate", "depth"),
    [(interop.from_lightgbm, 0), (interop.from_lightgbm, -1), (interop.from_xgboost, 0)],
)
def test_from_library_resolves_the_no_limit_depth(translate, depth):
    out = translate({"max_depth": depth}).to_dict()
    assert out["tree.max_depth"] == interop.UNCAPPED_DEPTH


@pytest.mark.parametrize(
    ("translate", "key"),
    [
        (interop.from_xgboost, "n_jobs"),
        (interop.from_lightgbm, "num_threads"),
        (interop.from_catboost, "thread_count"),
    ],
)
def test_from_library_resolves_all_cores_to_auto(translate, key):
    assert translate({key: -1}).to_dict()["parallel.n_threads"] == 0


def test_from_lightgbm_accepts_the_documented_aliases():
    assert interop.from_lightgbm(
        {
            "num_iterations": 100,
            "min_child_samples": 20,
            "bagging_fraction": 0.5,
            "subsample_freq": 1,
        }
    ).to_dict() == {
        **LEAFWISE,
        "booster.n_iters": 100,
        "tree.min_data_in_leaf": 20,
        "sampler.subsample": 0.5,
        "dispatch.sampler_name": "bernoulli",
    }


def test_from_lightgbm_ignores_a_bagging_fraction_without_a_bagging_freq():
    assert interop.from_lightgbm({"bagging_fraction": 0.5, "bagging_freq": 0}).to_dict() == LEAFWISE


def test_from_lightgbm_refuses_a_bagging_freq_above_one():
    with pytest.raises(ValueError, match=r"bagging_freq value 5.*accepted values"):
        interop.from_lightgbm({"bagging_fraction": 0.5, "bagging_freq": 5}, strict=False)


def test_from_lightgbm_selects_the_goss_sampler():
    for params in ({"boosting": "goss"}, {"data_sample_strategy": "goss", "top_rate": 0.3}):
        out = interop.from_lightgbm(params).to_dict()
        assert out["dispatch.sampler_name"] == "goss"
    assert out["sampler.top_rate"] == 0.3


@pytest.mark.parametrize(("stated", "rate"), [({}, 0.1), ({"drop_rate": 0.3}, 0.3)])
def test_from_lightgbm_dart_sets_the_drop_rate(stated, rate):
    out = interop.from_lightgbm({"boosting_type": "dart", **stated}).to_dict()
    assert out["booster.dart_drop_rate"] == rate


def test_from_lightgbm_ignores_a_drop_rate_outside_dart():
    assert interop.from_lightgbm({"drop_rate": 0.3}).to_dict() == LEAFWISE


def test_from_lightgbm_refuses_random_forest_mode():
    with pytest.raises(ValueError, match="boosting"):
        interop.from_lightgbm({"boosting": "rf"})


def test_from_lightgbm_translates_objectives():
    assert interop.from_lightgbm({"objective": "regression_l1"}).to_dict() == {
        **LEAFWISE,
        "dispatch.objective_name": "mae",
    }
    assert interop.from_lightgbm({"objective": "multiclass"}).to_dict() == {
        **LEAFWISE,
        "dispatch.objective_name": "softmax",
    }


@pytest.mark.parametrize(
    ("objective", "native"), [("quantile", "quantile_alpha"), ("huber", "huber_delta")]
)
@pytest.mark.parametrize(("stated", "alpha"), [({"alpha": 0.8}, 0.8), ({}, 0.9)])
def test_from_lightgbm_routes_alpha_by_objective(objective, native, stated, alpha):
    out = interop.from_lightgbm({"objective": objective, **stated}).to_dict()
    assert out == {**LEAFWISE, "dispatch.objective_name": objective, f"objective.{native}": alpha}


def test_from_lightgbm_reports_alpha_outside_its_objectives():
    with pytest.raises(ValueError, match="alpha"):
        interop.from_lightgbm({"alpha": 0.9})
    assert interop.from_lightgbm({"alpha": 0.9}, strict=False).to_dict() == LEAFWISE


def test_from_lightgbm_grows_leafwise_so_num_leaves_binds(toy_train):
    Xtr, ytr = toy_train
    p = interop.from_lightgbm({"num_leaves": 7, "max_depth": -1, "n_estimators": 1})
    assert p.to_dict()["dispatch.grower_name"] == "leafwise"
    leaves = bonsai.train(p, Xtr, ytr).predict_leaf(Xtr)
    assert len(set(leaves.ravel().tolist())) <= 7


# from_catboost ====================================================================================


def test_from_catboost_adds_the_border_fencepost():
    assert interop.from_catboost({"border_count": 254}).to_dict() == {
        **LEVELWISE,
        "bin_mapper.max_bin": 255,
    }


def test_from_catboost_defaults_to_the_symmetric_tree_policy():
    assert interop.from_catboost({"depth": 6}).to_dict()["dispatch.grower_name"] == "levelwise"
    explicit = interop.from_catboost({"grow_policy": "Depthwise"}).to_dict()
    assert explicit["dispatch.grower_name"] == "depthwise"


def test_from_catboost_translates_the_grow_policy():
    assert interop.from_catboost({"grow_policy": "SymmetricTree"}).to_dict() == LEVELWISE


def test_from_catboost_reports_a_leaf_cap_outside_lossguide():
    with pytest.raises(ValueError, match="max_leaves"):
        interop.from_catboost({"max_leaves": 31})
    lossguide = interop.from_catboost({"grow_policy": "Lossguide", "max_leaves": 31}).to_dict()
    assert lossguide == {**LEAFWISE, "tree.max_leaves": 31}


@pytest.mark.parametrize(("stated", "rate"), [({"subsample": 0.7}, 0.7), ({}, 0.66)])
def test_from_catboost_reads_a_bernoulli_bootstrap(stated, rate):
    out = interop.from_catboost({"bootstrap_type": "Bernoulli", **stated}).to_dict()
    assert out["dispatch.sampler_name"] == "bernoulli"
    assert out["sampler.subsample"] == rate


@pytest.mark.parametrize(
    ("stated", "native"),
    [
        ({}, {"sampler.subsample": 0.8}),
        ({"subsample": 0.6}, {"sampler.subsample": 0.6}),
        ({"mvs_reg": 0.1}, {"sampler.subsample": 0.8, "sampler.mvs_reg": 0.1}),
        ({"mvs_reg": 0.0}, {"sampler.subsample": 0.8, "sampler.mvs_reg": 0.0}),
    ],
)
def test_from_catboost_reads_an_mvs_bootstrap(stated, native):
    out = interop.from_catboost({"bootstrap_type": "MVS", **stated}).to_dict()
    assert out == {**LEVELWISE, "dispatch.sampler_name": "mvs", **native}


@pytest.mark.parametrize("stated", [{"subsample": 0.7}, {"mvs_reg": 0.1}])
def test_from_catboost_asks_for_the_bootstrap_type_a_sampling_key_needs(stated):
    with pytest.raises(ValueError, match=r"explicit bootstrap_type") as excinfo:
        interop.from_catboost(stated)
    assert next(iter(stated)) in str(excinfo.value)
    assert interop.from_catboost(stated, strict=False).to_dict() == LEVELWISE


@pytest.mark.parametrize(
    ("bootstrap", "key"), [("No", "subsample"), ("No", "mvs_reg"), ("Bernoulli", "mvs_reg")]
)
def test_from_catboost_reports_a_sampling_key_its_bootstrap_lacks(bootstrap, key):
    with pytest.raises(ValueError, match=key):
        interop.from_catboost({"bootstrap_type": bootstrap, key: 0.5})


def test_from_catboost_refuses_the_bayesian_bootstrap():
    with pytest.raises(ValueError, match=r"bootstrap_type value 'Bayesian'.*accepted values"):
        interop.from_catboost({"bootstrap_type": "Bayesian"}, strict=False)


def test_from_catboost_rejects_a_parametrized_loss():
    with pytest.raises(ValueError, match="loss_function"):
        interop.from_catboost({"loss_function": "Huber:delta=1.0"})


def test_from_catboost_drops_the_best_model_flag():
    assert interop.from_catboost({"use_best_model": False, "task_type": "GPU"}).to_dict() == (
        LEVELWISE
    )


# to_xgboost =======================================================================================


def test_to_xgboost_keeps_value_types():
    out = interop.to_xgboost({"tree.lambda_l2": 2.0, "booster.n_iters": 200})
    assert out == {"reg_lambda": 2.0, "n_estimators": 200}


def test_to_xgboost_accepts_params():
    """A Params renders to the same foreign dict as the equivalent pairs."""
    from bonsai.params import Params

    pairs = {"tree.lambda_l2": 2.0, "booster.n_iters": 200}
    assert interop.to_xgboost(Params.from_dict(dict(pairs))) == interop.to_xgboost(pairs)


def test_to_xgboost_picks_one_spelling_per_key():
    assert interop.to_xgboost({"booster.random_seed": 42}) == {"seed": 42}


def test_to_xgboost_drops_the_implied_sampler():
    assert interop.to_xgboost(
        [
            ("sampler.subsample", 0.8),
            ("dispatch.sampler_name", "bernoulli"),
        ]
    ) == {"subsample": 0.8}


@pytest.mark.parametrize("sampler", [{"dispatch.sampler_name": "all_rows"}, {}])
def test_to_xgboost_drops_a_subsample_the_sampler_never_reads(sampler):
    assert interop.to_xgboost({**sampler, "sampler.subsample": 0.5}) == {}


def test_to_xgboost_emits_the_leaf_cap_only_under_leafwise_growth():
    depthwise = {"dispatch.grower_name": "depthwise", "tree.max_depth": 6, "tree.max_leaves": 31}
    assert interop.to_xgboost(depthwise) == {"grow_policy": "depthwise", "max_depth": 6}
    leafwise = {**depthwise, **LEAFWISE}
    assert interop.to_xgboost(leafwise) == {
        "grow_policy": "lossguide",
        "max_depth": 6,
        "max_leaves": 31,
    }


def test_to_xgboost_turns_dart_on_with_its_drop_rate():
    assert interop.to_xgboost({"booster.dart_drop_rate": 0.5}) == {
        "rate_drop": 0.5,
        "booster": "dart",
    }
    assert interop.to_xgboost({"booster.dart_drop_rate": 0.0}) == {}


@pytest.mark.parametrize(
    ("translate", "sampler"),
    [
        (interop.to_xgboost, "goss"),
        (interop.to_catboost, "goss"),
        (interop.to_xgboost, "mvs"),
        (interop.to_lightgbm, "mvs"),
    ],
)
def test_to_library_refuses_a_sampler_it_lacks(translate, sampler):
    with pytest.raises(ValueError, match=r"dispatch\.sampler_name"):
        translate({"dispatch.sampler_name": sampler})


def test_to_xgboost_strict_names_every_unmappable_key():
    with pytest.raises(ValueError, match=r"tree\.min_data_in_leaf"):
        interop.to_xgboost({"tree.min_data_in_leaf": 20})


def test_to_xgboost_rejects_the_levelwise_grower():
    with pytest.raises(ValueError, match="grow_policy"):
        interop.to_xgboost({"dispatch.grower_name": "levelwise"})


# to_lightgbm ======================================================================================


def test_to_lightgbm_uses_the_canonical_names():
    assert interop.to_lightgbm(
        [
            ("tree.max_leaves", 63),
            ("tree.lambda_l2", 1.0),
            ("tree.min_data_in_leaf", 20),
            ("bin_mapper.max_bin", 255),
        ]
    ) == {
        "num_leaves": 63,
        "lambda_l2": 1.0,
        "min_data_in_leaf": 20,
        "max_bin": 255,
    }


def test_to_lightgbm_bags_every_tree_under_bernoulli():
    bernoulli = {"dispatch.sampler_name": "bernoulli", "sampler.subsample": 0.5}
    assert interop.to_lightgbm(bernoulli) == {"bagging_fraction": 0.5, "bagging_freq": 1}
    all_rows = {"dispatch.sampler_name": "all_rows", "sampler.subsample": 0.5}
    assert interop.to_lightgbm(all_rows) == {}


def test_to_lightgbm_turns_dart_on_with_its_drop_rate():
    assert interop.to_lightgbm({"booster.dart_drop_rate": 0.5}) == {
        "drop_rate": 0.5,
        "boosting": "dart",
    }


def test_to_lightgbm_keeps_goss_as_its_own_sampler():
    goss = {"dispatch.sampler_name": "goss", "sampler.top_rate": 0.3, "sampler.subsample": 0.5}
    out = interop.to_lightgbm(goss)
    assert out == {"data_sample_strategy": "goss", "top_rate": 0.3}
    assert interop.from_lightgbm(out).to_dict()["dispatch.sampler_name"] == "goss"


@pytest.mark.parametrize(
    ("objective", "native", "default"),
    [("quantile", "quantile_alpha", 0.5), ("huber", "huber_delta", 1.0)],
)
def test_to_lightgbm_carries_the_loss_parameter_as_alpha(objective, native, default):
    pairs = {"dispatch.objective_name": objective}
    assert interop.to_lightgbm(pairs) == {"objective": objective, "alpha": default}
    stated = {**pairs, f"objective.{native}": 0.8}
    assert interop.to_lightgbm(stated) == {"objective": objective, "alpha": 0.8}


def test_to_library_drops_loss_parameters_another_objective_reads():
    pairs = {"objective.quantile_alpha": 0.8, "objective.huber_delta": 2.0}
    assert interop.to_lightgbm(pairs) == {}
    assert interop.to_xgboost(pairs, strict=False) == {}


def test_to_lightgbm_drops_the_grower_name():
    assert interop.to_lightgbm({"dispatch.grower_name": "leafwise"}) == {}


# to_catboost ======================================================================================


def test_to_catboost_subtracts_the_border_fencepost():
    assert interop.to_catboost({"bin_mapper.max_bin": 255}) == {"border_count": 254}


def test_to_catboost_leaves_disabled_early_stopping_unset():
    assert interop.to_catboost({"booster.n_iters": 5, "booster.early_stopping_rounds": 0}) == {
        "iterations": 5
    }


@pytest.mark.parametrize(("stated", "rate"), [({"sampler.subsample": 0.7}, 0.7), ({}, 1.0)])
def test_to_catboost_draws_bernoulli_rows(stated, rate):
    out = interop.to_catboost({"dispatch.sampler_name": "bernoulli", **stated})
    assert out == {"bootstrap_type": "Bernoulli", "subsample": rate}


@pytest.mark.parametrize(
    ("stated", "foreign"),
    [
        ({"sampler.subsample": 0.5}, {"subsample": 0.5}),
        ({}, {"subsample": 1.0}),
        ({"sampler.subsample": 0.5, "sampler.mvs_reg": -1.0}, {"subsample": 0.5}),
        ({"sampler.subsample": 0.5, "sampler.mvs_reg": 0.2}, {"subsample": 0.5, "mvs_reg": 0.2}),
        ({"sampler.subsample": 0.5, "sampler.mvs_reg": 0.0}, {"subsample": 0.5, "mvs_reg": 0.0}),
    ],
)
def test_to_catboost_draws_mvs_rows(stated, foreign):
    out = interop.to_catboost({"dispatch.sampler_name": "mvs", **stated})
    assert out == {"bootstrap_type": "MVS", **foreign}


def test_to_catboost_drops_an_mvs_reg_the_sampler_never_reads():
    out = interop.to_catboost({"dispatch.sampler_name": "all_rows", "sampler.mvs_reg": 0.2})
    assert out == {"bootstrap_type": "No"}


def test_to_catboost_samples_no_rows_under_all_rows():
    assert interop.to_catboost({"dispatch.sampler_name": "all_rows"}) == {"bootstrap_type": "No"}


def test_to_catboost_maps_a_cuda_grower_to_its_growth_policy():
    assert interop.to_catboost({"dispatch.grower_name": "cuda_levelwise"}) == {
        "grow_policy": "SymmetricTree"
    }


# model shrinkage ==================================================================================

SHRUNK_INIT = {"booster.model_shrink_init": True}
ONE_CONSTRAINT = [1, 0, 0]


def test_from_catboost_shrinks_the_initial_score_with_a_rate():
    out = interop.from_catboost({"model_shrink_rate": 0.05}).to_dict()
    assert out == {"booster.model_shrink_rate": 0.05, **SHRUNK_INIT, **LEVELWISE}


@pytest.mark.parametrize(
    ("mode", "native_mode", "rate"),
    [({}, {}, 0.01), ({"model_shrink_mode": "Decreasing"}, {"mode": "decreasing"}, 0.2)],
)
def test_from_catboost_states_the_rate_a_constraint_sets(mode, native_mode, rate):
    out = interop.from_catboost({"monotone_constraints": ONE_CONSTRAINT, **mode}).to_dict()
    assert out == {
        "tree.monotone_constraints": ONE_CONSTRAINT,
        "booster.model_shrink_rate": rate,
        **{f"booster.model_shrink_{leaf}": value for leaf, value in native_mode.items()},
        **SHRUNK_INIT,
        **LEVELWISE,
    }


@pytest.mark.parametrize(
    "stated",
    [
        {"monotone_constraints": [0, 0, 0]},
        {"monotone_constraints": ONE_CONSTRAINT, "model_shrink_rate": 0.0},
        {"depth": 6},
    ],
)
def test_from_catboost_sets_no_rate_where_catboost_sets_none(stated):
    out = interop.from_catboost(stated).to_dict()
    assert out.get("booster.model_shrink_rate", 0.0) == 0.0
    assert "booster.model_shrink_init" not in out


@pytest.mark.parametrize("native", [ONE_CONSTRAINT, "1,0,0", {"f0": 1}])
def test_to_catboost_turns_off_the_rate_a_constraint_would_set(native):
    out = interop.to_catboost({"tree.monotone_constraints": native})
    assert out["model_shrink_rate"] == 0.0
    assert "model_shrink_rate" not in interop.to_catboost({"tree.monotone_constraints": [0, 0]})


def test_to_catboost_refuses_a_rate_that_keeps_the_initial_score():
    for strict in (True, False):
        with pytest.raises(ValueError, match=r"unless booster\.model_shrink_init=True"):
            interop.to_catboost({"booster.model_shrink_rate": 0.01}, strict=strict)
    assert interop.to_catboost({"booster.model_shrink_rate": 0.0}) == {"model_shrink_rate": 0.0}


def test_to_catboost_sends_the_rate_and_mode_with_a_shrunk_initial_score():
    pairs = {
        "booster.model_shrink_rate": 0.3,
        "booster.model_shrink_mode": "decreasing",
        **SHRUNK_INIT,
    }
    assert interop.to_catboost(pairs) == {
        "model_shrink_rate": 0.3,
        "model_shrink_mode": "Decreasing",
    }


def test_round_trip_keeps_a_constrained_catboost_default():
    p = interop.from_catboost({"monotone_constraints": ONE_CONSTRAINT})
    assert interop.to_catboost(p) == {
        "monotone_constraints": ONE_CONSTRAINT,
        "model_shrink_rate": 0.01,
        "grow_policy": "SymmetricTree",
    }


@pytest.mark.parametrize("translate", [interop.to_xgboost, interop.to_lightgbm])
def test_shrinkage_has_no_counterpart_outside_catboost(translate):
    with pytest.raises(ValueError, match="model_shrink_rate"):
        translate({"booster.model_shrink_rate": 0.01})


@pytest.mark.parametrize(
    "stated",
    [
        {"monotone_constraints": ONE_CONSTRAINT},
        {"monotone_constraints": ONE_CONSTRAINT, "model_shrink_mode": "Decreasing"},
        {"monotone_constraints": [0, 0, 0]},
        {"monotone_constraints": ONE_CONSTRAINT, "model_shrink_rate": 0.0},
        {},
    ],
)
def test_the_translated_rate_is_the_one_catboost_resolves(stated):
    """Pins the CatBoost behavior the table encodes against the installed package."""
    catboost = pytest.importorskip("catboost")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 3))
    model = catboost.CatBoostRegressor(
        iterations=2, verbose=0, allow_writing_files=False, **stated
    ).fit(x, x[:, 0])
    resolved = model.get_all_params()["model_shrink_rate"]
    translated = interop.from_catboost(stated).to_dict().get("booster.model_shrink_rate", 0.0)
    assert translated == pytest.approx(resolved, rel=1e-6)


# constraints ======================================================================================


@pytest.mark.parametrize("native", [[1, -1, 0], "1,-1,0"])
def test_to_xgboost_emits_monotone_constraints_as_a_tuple(native):
    out = interop.to_xgboost({"tree.monotone_constraints": native})
    assert out == {"monotone_constraints": (1, -1, 0)}


@pytest.mark.parametrize("translate", [interop.from_xgboost, interop.from_catboost])
@pytest.mark.parametrize("foreign", ["(1,-1,0)", "(1, -1, 0)", np.array([1, -1, 0])])
def test_from_library_parses_monotone_constraints_to_a_list(translate, foreign):
    out = translate({"monotone_constraints": foreign}).to_dict()
    assert out["tree.monotone_constraints"] == [1, -1, 0]


def test_from_xgboost_refuses_an_unparseable_monotone_value():
    with pytest.raises(ValueError, match="monotone_constraints"):
        interop.from_xgboost({"monotone_constraints": "(1,up)"})


@pytest.mark.parametrize("native", [["0,1", "2,3"], "0+1,2+3"])
def test_to_lightgbm_emits_interaction_groups_as_index_lists(native):
    out = interop.to_lightgbm({"tree.interaction_constraints": native})
    assert out == {"interaction_constraints": [[0, 1], [2, 3]]}


def test_to_xgboost_emits_interaction_groups_as_a_json_index_string():
    out = interop.to_xgboost({"tree.interaction_constraints": ["0,1", "2,3"]})
    assert out == {"interaction_constraints": "[[0, 1], [2, 3]]"}


@pytest.mark.parametrize(
    ("translate", "foreign"),
    [(interop.from_lightgbm, [[0, 1], [2, 3]]), (interop.from_xgboost, "[[0, 1], [2, 3]]")],
)
def test_from_library_translates_interaction_index_lists(translate, foreign):
    out = translate({"interaction_constraints": foreign}).to_dict()
    assert out["tree.interaction_constraints"] == ["0,1", "2,3"]


def test_from_xgboost_refuses_named_interaction_groups():
    with pytest.raises(ValueError, match="feature names"):
        interop.from_xgboost({"interaction_constraints": [["age", "debt"]]})


# round trips ======================================================================================


def test_round_trip_preserves_the_shared_knobs():
    original = {
        "learning_rate": 0.05,
        "max_depth": 6,
        "reg_lambda": 1.0,
        "max_bin": 255,
        "seed": 42,
    }
    p = interop.from_xgboost(original)
    assert interop.to_xgboost(p) == original


def test_round_trip_survives_the_catboost_fencepost():
    p = interop.from_catboost({"border_count": 254, "grow_policy": "SymmetricTree"})
    assert interop.to_catboost(p) == {"border_count": 254, "grow_policy": "SymmetricTree"}


@pytest.mark.parametrize("regularizer", [{}, {"mvs_reg": 0.1}])
def test_round_trip_keeps_an_mvs_bootstrap(regularizer):
    original = {"bootstrap_type": "MVS", "subsample": 0.6, **regularizer}
    out = interop.to_catboost(interop.from_catboost(original))
    assert out == {**original, "grow_policy": "SymmetricTree"}


@pytest.mark.parametrize("bootstrap", ["Bernoulli", "MVS"])
def test_the_translated_subsample_is_the_one_catboost_resolves(bootstrap):
    """Pins the CatBoost defaults the table encodes against the installed package."""
    catboost = pytest.importorskip("catboost")
    x = np.random.default_rng(0).standard_normal((200, 3))
    model = catboost.CatBoostRegressor(
        iterations=2, verbose=0, allow_writing_files=False, bootstrap_type=bootstrap
    ).fit(x, x[:, 0])
    resolved = model.get_all_params()["subsample"]
    translated = interop.from_catboost({"bootstrap_type": bootstrap}).to_dict()
    assert translated["sampler.subsample"] == pytest.approx(resolved, rel=1e-6)


def test_every_native_key_is_reachable_from_the_reverse_index():
    """Each library's reverse index must be unambiguous: one outbound
    spelling per bonsai key, or a translated config would depend on table
    order.
    """
    for library in (interop._XGBOOST, interop._LIGHTGBM, interop._CATBOOST):
        canonical = [knob.native for knob in library.knobs]
        assert len(canonical) == len(set(canonical)), library.name


def test_multiclass_class_counts_translate_in_both_directions():
    """num_class / classes_count map to objective.n_classes and back."""
    p = interop.from_lightgbm({"objective": "multiclass", "num_class": 4})
    assert p.to_dict()["objective.n_classes"] == 4
    assert interop.to_lightgbm(p) == {"objective": "multiclass", "num_class": 4}

    p = interop.from_xgboost({"objective": "multi:softprob", "num_class": 4})
    assert p.to_dict()["objective.n_classes"] == 4

    p = interop.from_catboost({"loss_function": "MultiClass", "classes_count": 4})
    assert p.to_dict()["objective.n_classes"] == 4
    assert interop.to_catboost(p)["classes_count"] == 4


def test_non_multiclass_exports_carry_no_class_count():
    """The registry default n_classes=3 must not leak into regression dicts."""
    pairs = [("dispatch.objective_name", "mse"), ("objective.n_classes", 3)]
    assert "num_class" not in interop.to_lightgbm(pairs, strict=False)
    assert "num_class" not in interop.to_xgboost(pairs, strict=False)
    assert "classes_count" not in interop.to_catboost(pairs, strict=False)
