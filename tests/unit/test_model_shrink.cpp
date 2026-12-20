#include "bonsai/bin_mappers.hpp"
#include "bonsai/booster.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/config/errors.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/io/model.hpp"
#include "bonsai/model_shrink.hpp"
#include "bonsai/registry/make_booster.hpp"
#include "bonsai/types.hpp"
#include "test_booster_helpers.hpp"
#include "test_grower_helpers.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace bonsai; // NOLINT

namespace
{
constexpr size_t k_rows     = 1200;
constexpr size_t k_features = 5;
constexpr size_t k_targets  = 3;

struct Table
{
    std::vector<float> X;
    std::vector<float> y;
    std::vector<float> classes;
    std::vector<float> block;
    features_view      view() const
    {
        return features_view{X.data(), k_rows, k_features};
    }
};

Table make_table(float offset = 0.0F)
{
    Table    t;
    uint32_t state = 2024U;
    auto     next  = [&]
    {
        state = (state * 1664525U) + 1013904223U;
        return static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
    };
    t.X.resize(k_rows * k_features);
    for (float &x : t.X)
    {
        x = next();
    }
    t.y.resize(k_rows);
    t.classes.resize(k_rows);
    t.block.resize(k_rows * k_targets);
    for (size_t i = 0; i < k_rows; ++i)
    {
        float const a = t.X[i * k_features];
        float const b = t.X[(i * k_features) + 1];
        float const c = t.X[(i * k_features) + 2];
        t.y[i]        = offset + (2.0F * a) + std::sin(6.0F * b) - c + (0.2F * next());
        t.classes[i]  = a + b > 1.2F ? 2.0F : (c > 0.5F ? 1.0F : 0.0F);
        t.block[(i * k_targets) + 0] = t.y[i];
        t.block[(i * k_targets) + 1] = (3.0F * b) - a + (0.2F * next());
        t.block[(i * k_targets) + 2] = (a > 0.5F ? 1.0F : -1.0F) * c;
    }
    return t;
}

struct Shrink
{
    float       rate = 1.0F;
    std::string mode = "constant";
    bool        init = false;
};

// Both modes, and the initial score shrunk or kept.
std::vector<Shrink> shrink_arms()
{
    return {{.rate = 0.5F, .mode = "constant", .init = false},
            {.rate = 0.5F, .mode = "constant", .init = true},
            {.rate = 0.3F, .mode = "decreasing", .init = false}};
}

Config config_for(std::string_view objective, std::string_view grower,
                  Shrink const &shrink)
{
    Config cfg{};
    cfg.dispatch.objective_name          = std::string{objective};
    cfg.dispatch.grower_name             = std::string{grower};
    cfg.tree_config.max_depth            = 3;
    cfg.tree_config.max_leaves           = 8;
    cfg.tree_config.min_data_in_leaf     = 2;
    cfg.booster_config.learning_rate     = 0.2F;
    cfg.booster_config.model_shrink_rate = shrink.rate;
    cfg.booster_config.model_shrink_mode = shrink.mode;
    cfg.booster_config.model_shrink_init = shrink.init;
    if (objective == "softmax")
    {
        cfg.objective.n_classes = 3;
    }
    if (objective == "mse_k")
    {
        cfg.dispatch.objective_name = "mse";
        cfg.objective.n_targets     = k_targets;
    }
    return cfg;
}

std::vector<float> labels_for(Table const &t, std::string_view objective)
{
    if (objective == "softmax")
    {
        return t.classes;
    }
    if (objective == "mse_k")
    {
        return t.block;
    }
    if (objective == "logloss")
    {
        std::vector<float> binary(k_rows);
        std::ranges::transform(t.classes, binary.begin(),
                               [](float c) { return c > 0.5F ? 1.0F : 0.0F; });
        return binary;
    }
    return t.y;
}

struct Fixture
{
    Table              table;
    std::vector<float> labels;
    BinMappers         mappers;
    Dataset            train;

    explicit Fixture(std::string_view objective, float offset = 0.0F)
        : table(make_table(offset)), labels(labels_for(table, objective)),
          mappers(BinMappers::fit(table.view(), {"a", "b", "c", "d", "e"},
                                  BinMapperConfig{})),
          train(Dataset::bin(table.view(), labels, mappers, {}))
    {
    }
};

// A fit that keeps a set's raw scores the way the fit driver keeps its
// validation scores: seeded before the first round, advanced by each round's
// trees as they land. These are the training-time running scores.
struct Tracked
{
    std::unique_ptr<ITrainableBooster> booster;
    std::vector<float>                 scores;
};

Tracked fit_tracking(Config const &cfg, Fixture const &f, size_t rounds)
{
    Tracked out{.booster = make_booster(cfg), .scores = {}};
    out.scores.resize(k_rows * out.booster->score_width());
    for (size_t r = 0; r < rounds; ++r)
    {
        out.booster->update_one_iter(f.train);
        if (r == 0)
        {
            out.booster->seed_validation_scores(f.table.view(), out.scores, 0);
        }
        out.booster->accumulate_last_round(f.table.view(), out.scores);
    }
    return out;
}

std::unique_ptr<ITrainableBooster> fit(Config const &cfg, Fixture const &f,
                                       size_t rounds)
{
    auto booster = make_booster(cfg);
    for (size_t r = 0; r < rounds; ++r)
    {
        booster->update_one_iter(f.train);
    }
    booster->end_fit();
    return booster;
}

std::vector<float> predictions(IBooster const &booster, Fixture const &f,
                               size_t n_rounds = 0)
{
    std::vector<float> out(k_rows * booster.prediction_width());
    booster.predict_at(f.table.view(), out, n_rounds);
    return out;
}

void require_close(std::vector<float> const &got, std::vector<float> const &want)
{
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i)
    {
        REQUIRE(got[i] == Catch::Approx(want[i]).epsilon(2e-5).margin(2e-5));
    }
}

double r_squared(std::vector<float> const &pred, std::vector<float> const &y)
{
    double mean = 0.0;
    for (float const v : y)
    {
        mean += v;
    }
    mean /= static_cast<double>(y.size());
    double residual = 0.0;
    double total    = 0.0;
    for (size_t i = 0; i < y.size(); ++i)
    {
        residual += (y[i] - pred[i]) * (y[i] - pred[i]);
        total += (y[i] - mean) * (y[i] - mean);
    }
    return 1.0 - (residual / total);
}

using StumpBooster = Booster<MSEObjective, DepthwiseGrower<>, AllRowsSampler>;

// Four rows one cut separates, an unregularized stump per round, a learning
// rate of one half: every number a round produces is a dyadic fraction, so
// the cases below compare with ==.
Config stump_config(Shrink const &shrink)
{
    Config cfg{};
    cfg.tree_config.max_depth            = 1;
    cfg.tree_config.lambda_l2            = 0.0F;
    cfg.tree_config.min_child_hess       = 0.0F;
    cfg.tree_config.min_data_in_leaf     = 0;
    cfg.booster_config.learning_rate     = 0.5F;
    cfg.booster_config.model_shrink_rate = shrink.rate;
    cfg.booster_config.model_shrink_mode = shrink.mode;
    cfg.booster_config.model_shrink_init = shrink.init;
    return cfg;
}

detail::ColumnBatch stump_batch(float low, float high)
{
    return detail::ColumnBatch{
        .features      = {{0.0F, 0.1F, 0.9F, 1.0F}},
        .labels        = {low, low, high, high},
        .weights       = {},
        .feature_names = {"a"},
    };
}

struct Stumps
{
    detail::ColumnBatch batch;
    Dataset             train;
    test::RawFeatures   raw;
    StumpBooster        booster;

    Stumps(Shrink const &shrink, float low, float high, size_t rounds)
        : batch(stump_batch(low, high)), train(test::make_dataset(batch)),
          raw(test::to_raw(batch)), booster(stump_config(shrink))
    {
        for (size_t r = 0; r < rounds; ++r)
        {
            booster.update_one_iter(train);
        }
    }

    std::vector<float> predict(size_t n_rounds = 0) const
    {
        std::vector<float> out(4);
        booster.predict_at(raw.view(), out, n_rounds);
        return out;
    }

    float stored_leaf(size_t tree, size_t row) const
    {
        std::vector<float> out(4, 0.0F);
        booster.trees()[tree].predict(raw.view(), out);
        return out[row];
    }
};
} // namespace

TEST_CASE("ModelShrink: three constant rounds land on the values written out",
          "[model_shrink][fit]")
{
    Stumps s({.rate = 1.0F, .mode = "constant", .init = false}, -1.0F, +1.0F, 3);

    SECTION("the running model is each round's half of the last plus its tree")
    {
        CHECK(s.predict(1) == std::vector<float>{-0.5F, -0.5F, 0.5F, 0.5F});
        CHECK(s.predict(2) == std::vector<float>{-0.625F, -0.625F, 0.625F, 0.625F});
        CHECK(s.predict() ==
              std::vector<float>{-0.65625F, -0.65625F, 0.65625F, 0.65625F});
    }
    SECTION("a tree is stored divided by what its round had kept")
    {
        CHECK(s.stored_leaf(0, 0) == -1.0F);
        CHECK(s.stored_leaf(1, 0) == -1.5F);
        CHECK(s.stored_leaf(2, 0) == -2.75F);
        CHECK(s.booster.model_shrink().kept() == std::vector<double>{1.0, 0.5, 0.25});
    }
    SECTION("settling leaves a plain sum of trees and the same predictions")
    {
        s.booster.end_fit();
        CHECK(s.stored_leaf(0, 0) == -0.25F);
        CHECK(s.stored_leaf(1, 0) == -0.375F);
        CHECK(s.stored_leaf(2, 3) == 0.6875F);
        CHECK(s.booster.model_shrink().model_scale(3) == 1.0);
        CHECK(s.predict() ==
              std::vector<float>{-0.65625F, -0.65625F, 0.65625F, 0.65625F});
        CHECK(s.predict(2) == std::vector<float>{-0.625F, -0.625F, 0.625F, 0.625F});
        CHECK(s.predict(1) == std::vector<float>{-0.5F, -0.5F, 0.5F, 0.5F});
    }
}

TEST_CASE("ModelShrink: decreasing mode divides the rate by the round",
          "[model_shrink][fit]")
{
    Stumps s({.rate = 0.5F, .mode = "decreasing", .init = false}, -1.0F, +1.0F, 3);
    CHECK(s.booster.model_shrink().kept() == std::vector<double>{1.0, 0.5, 0.375});
    CHECK(s.predict(2) == std::vector<float>{-0.625F, -0.625F, 0.625F, 0.625F});
    CHECK(s.predict() ==
          std::vector<float>{-0.734375F, -0.734375F, 0.734375F, 0.734375F});
    s.booster.end_fit();
    CHECK(s.stored_leaf(0, 0) == -0.375F);
    CHECK(s.stored_leaf(1, 0) == -0.5625F);
    CHECK(s.stored_leaf(2, 0) == -0.53125F);
}

TEST_CASE("ModelShrink: the initial score is the anchor unless it shrinks too",
          "[model_shrink][fit]")
{
    SECTION("by default the trees shrink toward the initial score")
    {
        Stumps s({.rate = 1.0F, .mode = "constant", .init = false}, 1.0F, 3.0F, 3);
        CHECK(s.predict() ==
              std::vector<float>{1.34375F, 1.34375F, 2.65625F, 2.65625F});
        s.booster.end_fit();
        CHECK(s.booster.init_score() == 2.0F);
    }
    SECTION("model_shrink_init shrinks the initial score with them")
    {
        Stumps s({.rate = 1.0F, .mode = "constant", .init = true}, 1.0F, 3.0F, 3);
        CHECK(s.predict(1) == std::vector<float>{1.5F, 1.5F, 2.5F, 2.5F});
        CHECK(s.predict() ==
              std::vector<float>{0.71875F, 0.71875F, 2.03125F, 2.03125F});
        s.booster.end_fit();
        CHECK(s.booster.init_score() == 0.5F);
        CHECK(s.predict() ==
              std::vector<float>{0.71875F, 0.71875F, 2.03125F, 2.03125F});
        CHECK(s.predict(1) == std::vector<float>{1.5F, 1.5F, 2.5F, 2.5F});
    }
}

// INVARIANT: shrunk-model-predicts-its-running-scores
// Under model shrinkage a round multiplies the running raw scores by its
// factor before it takes gradients, and the model keeps the product of those
// factors beside trees stored at one fixed scale each. The model's prediction
// is therefore the running scores the fit ended on, for every objective and
// grower, in both modes, with the initial score shrunk or not, before the
// fit is closed and after, and after a save and a load.
TEST_CASE("ModelShrink: a shrunk model predicts the scores its fit ended on",
          "[model_shrink][invariant]")
{
    auto const objective = GENERATE(as<std::string>{}, "mse", "logloss", "mse_k");
    auto const grower =
        GENERATE(as<std::string>{}, "depthwise", "leafwise", "levelwise");
    auto const shrink = GENERATE(from_range(shrink_arms()));
    CAPTURE(objective, grower, shrink.mode, shrink.init);

    Fixture const f(objective);
    Config const  cfg     = config_for(objective, grower, shrink);
    Tracked       tracked = fit_tracking(cfg, f, 9);

    require_close(predictions(*tracked.booster, f), tracked.scores);
    tracked.booster->end_fit();
    require_close(predictions(*tracked.booster, f), tracked.scores);

    auto const loaded = io::load_booster_bytes(
        io::save_booster_bytes(*tracked.booster, f.mappers, cfg), "");
    CHECK(predictions(*loaded.booster, f) == predictions(*tracked.booster, f));
    CHECK(predictions(*loaded.booster, f, 4) == predictions(*tracked.booster, f, 4));
}

TEST_CASE("ModelShrink: a shrunk softmax fit scores as its running logits do",
          "[model_shrink][fit]")
{
    auto const    init = GENERATE(false, true);
    Fixture const f("softmax");
    Config const  cfg     = config_for("softmax", "depthwise",
                                       {.rate = 0.5F, .mode = "constant", .init = init});
    Tracked       tracked = fit_tracking(cfg, f, 7);
    tracked.booster->end_fit();
    float const loss = tracked.booster->eval(f.table.view(), f.labels);
    CHECK(tracked.booster->validation_loss(tracked.scores, f.labels) ==
          Catch::Approx(loss).epsilon(1e-5));

    auto const loaded = io::load_booster_bytes(
        io::save_booster_bytes(*tracked.booster, f.mappers, cfg), "");
    CHECK(loaded.booster->eval(f.table.view(), f.labels) == loss);
    CHECK_FALSE(loaded.booster->device_plan_available(3));
}

// INVARIANT: shrunk-model-is-its-rounds
// A shrunk model cut at round k is the model a fit of exactly k rounds
// returns, whether the cut is asked of predict, taken by truncate, or read
// off a staged prediction: the record holds every round's kept product, so
// the first k rounds rescale by one number and no tree is fitted again.
TEST_CASE("ModelShrink: a model cut at round k is the fit of k rounds",
          "[model_shrink][invariant]")
{
    auto const grower =
        GENERATE(as<std::string>{}, "depthwise", "leafwise", "levelwise");
    auto const shrink = GENERATE(from_range(shrink_arms()));
    CAPTURE(grower, shrink.mode, shrink.init);

    Fixture const f("mse");
    Config const  cfg  = config_for("mse", grower, shrink);
    auto const    full = fit(cfg, f, 10);

    std::vector<float> staged(10 * k_rows);
    full->predict_staged(f.table.view(), staged);

    for (size_t const k : {size_t{1}, size_t{2}, size_t{5}, size_t{10}})
    {
        auto const               whole = fit(cfg, f, k);
        std::vector<float> const want  = predictions(*whole, f);
        require_close(predictions(*full, f, k), want);

        std::vector<float> const stage(
            staged.begin() + static_cast<std::ptrdiff_t>((k - 1) * k_rows),
            staged.begin() + static_cast<std::ptrdiff_t>(k * k_rows));
        CHECK(stage == predictions(*full, f, k));

        auto cut = fit(cfg, f, 10);
        cut->truncate(k);
        cut->end_fit();
        require_close(predictions(*cut, f), want);
    }
}

// A K-target fit at a nonzero rate against K single-target fits at the same
// rate, bit for bit: each output shrinks toward its own anchor through the
// arithmetic a width-1 fit runs.
void require_shrunk_targets_match_single_fits(std::string_view grower, bool init)
{
    Fixture const f("mse_k");
    Shrink const  shrink{.rate = 0.5F, .mode = "constant", .init = init};
    auto const    wide = fit(config_for("mse_k", grower, shrink), f, 8);
    REQUIRE(wide->prediction_width() == k_targets);
    std::vector<float> const got = predictions(*wide, f);

    for (size_t k = 0; k < k_targets; ++k)
    {
        std::vector<float> column(k_rows);
        for (size_t i = 0; i < k_rows; ++i)
        {
            column[i] = f.table.block[(i * k_targets) + k];
        }
        Dataset const narrow = Dataset::bin(f.table.view(), column, f.mappers, {});
        auto          single = make_booster(config_for("mse", grower, shrink));
        for (size_t r = 0; r < 8; ++r)
        {
            single->update_one_iter(narrow);
        }
        single->end_fit();
        std::vector<float> want(k_rows);
        single->predict(f.table.view(), want);
        for (size_t i = 0; i < k_rows; ++i)
        {
            REQUIRE(got[(i * k_targets) + k] == want[i]);
        }
    }
}

TEST_CASE("ModelShrink: a K-target fit shrinks each output as its own fit does",
          "[model_shrink][fit]")
{
    auto const init   = GENERATE(false, true);
    auto const grower = GENERATE(as<std::string>{}, "depthwise", "levelwise");
    CAPTURE(grower, init);
    require_shrunk_targets_match_single_fits(grower, init);
}

TEST_CASE("ModelShrink: a K-target device fit shrinks each output as its own fit does",
          "[cuda][model_shrink][fit]")
{
    test::skip_without_cuda("device shrinkage needs a usable CUDA device");
    auto const init   = GENERATE(false, true);
    auto const grower = GENERATE(as<std::string>{}, "cuda_depthwise", "cuda_levelwise");
    CAPTURE(grower, init);
    require_shrunk_targets_match_single_fits(grower, init);
}

TEST_CASE("ModelShrink: a K-target model cut at round k is the fit of k rounds",
          "[model_shrink][fit]")
{
    Fixture const f("mse_k");
    Config const  cfg  = config_for("mse_k", "levelwise",
                                    {.rate = 0.5F, .mode = "constant", .init = false});
    auto const    full = fit(cfg, f, 8);
    require_close(predictions(*full, f, 3), predictions(*fit(cfg, f, 3), f));

    Config plain                           = cfg;
    plain.booster_config.model_shrink_rate = 0.0F;
    CHECK(predictions(*full, f) != predictions(*fit(plain, f, 8), f));
}

TEST_CASE("ModelShrink: the binned validation walk shrinks as the raw one does",
          "[model_shrink][fit]")
{
    Fixture const f("mse");
    Config const  cfg = config_for("mse", "depthwise",
                                   {.rate = 0.5F, .mode = "constant", .init = false});
    Tracked const raw = fit_tracking(cfg, f, 6);

    auto               booster = make_booster(cfg);
    std::vector<float> binned(k_rows);
    for (size_t r = 0; r < 6; ++r)
    {
        booster->update_one_iter(f.train);
        if (r == 0)
        {
            booster->seed_validation_scores(f.table.view(), binned, 0);
        }
        booster->accumulate_last_round_binned(f.train, binned);
    }
    CHECK(binned == raw.scores);
}

// INVARIANT: shrunk-init-loses-an-uncentered-target
// Shrinking the initial score with the trees, as CatBoost does, makes every
// round re-learn the part of the target mean the factor took away, so on a
// target far from zero the fit settles short of the mean by many times the
// target's spread. Shrinking the trees toward the initial score, the default,
// does not depend on where the target sits.
TEST_CASE("ModelShrink: a shrunk initial score cannot hold an uncentered target",
          "[model_shrink][invariant]")
{
    Fixture const f("mse", 2000.0F);
    auto const    r2 = [&](bool init)
    {
        Config const cfg = config_for(
            "mse", "depthwise", {.rate = 0.25F, .mode = "constant", .init = init});
        return r_squared(predictions(*fit(cfg, f, 40), f), f.labels);
    };
    CHECK(r2(false) > 0.5);
    CHECK(r2(true) < -100.0);

    Fixture const centered("mse");
    auto const    centered_r2 = [&](bool init)
    {
        Config const cfg = config_for(
            "mse", "depthwise", {.rate = 0.25F, .mode = "constant", .init = init});
        return r_squared(predictions(*fit(cfg, centered, 40), centered),
                         centered.labels);
    };
    CHECK(centered_r2(false) > 0.5);
    CHECK(centered_r2(true) > 0.5);
}

TEST_CASE("ModelShrink: a monotone constraint holds in a shrunk model",
          "[model_shrink][fit]")
{
    auto const grower =
        GENERATE(as<std::string>{}, "depthwise", "leafwise", "levelwise");
    CAPTURE(grower);
    Fixture const f("mse");
    Config        cfg =
        config_for("mse", grower, {.rate = 1.0F, .mode = "constant", .init = false});
    cfg.tree_config.monotone_constraints = {1, 0, 0, 0, 0};
    auto const booster                   = fit(cfg, f, 12);

    constexpr size_t   k_steps = 21;
    std::vector<float> rows(k_steps * k_features);
    std::vector<float> pred(k_steps);
    for (size_t base = 0; base < 60; ++base)
    {
        for (size_t s = 0; s < k_steps; ++s)
        {
            std::copy_n(
                f.table.X.begin() + static_cast<std::ptrdiff_t>(base * k_features),
                k_features, rows.begin() + static_cast<std::ptrdiff_t>(s * k_features));
            rows[s * k_features] =
                static_cast<float>(s) / static_cast<float>(k_steps - 1);
        }
        booster->predict(features_view{rows.data(), k_steps, k_features}, pred);
        REQUIRE(std::ranges::is_sorted(pred));
    }
}

TEST_CASE("ModelShrink: SHAP contributions sum to a shrunk model's prediction",
          "[model_shrink][fit]")
{
    auto const               init = GENERATE(false, true);
    Fixture const            f("mse", 3.0F);
    Config const             cfg     = config_for("mse", "depthwise",
                                                  {.rate = 0.5F, .mode = "constant", .init = init});
    auto const               booster = fit(cfg, f, 6);
    std::vector<float> const pred    = predictions(*booster, f);
    std::vector<double>      phi(k_rows * (k_features + 1));
    booster->pred_contribs(f.table.view(), phi, k_features);
    for (size_t i = 0; i < k_rows; ++i)
    {
        double sum = 0.0;
        for (size_t c = 0; c <= k_features; ++c)
        {
            sum += phi[(i * (k_features + 1)) + c];
        }
        REQUIRE(sum == Catch::Approx(pred[i]).epsilon(1e-5).margin(1e-5));
    }
}

TEST_CASE("ModelShrink: a fit that forgets fast keeps its stored leaves in range",
          "[model_shrink][edge]")
{
    Fixture const f("mse");
    Config        cfg                = config_for("mse", "depthwise",
                                                  {.rate = 1.0F, .mode = "constant", .init = false});
    cfg.booster_config.learning_rate = 0.9F;
    Tracked tracked                  = fit_tracking(cfg, f, 14);

    auto const &concrete =
        dynamic_cast<Booster<MSEObjective, DepthwiseGrower<>, AllRowsSampler> const &>(
            *tracked.booster);
    CHECK(concrete.model_shrink().kept().back() < 1e-12);
    CHECK(concrete.model_shrink().base() == 1.0 / 4294967296.0);

    require_close(predictions(*tracked.booster, f), tracked.scores);
    tracked.booster->end_fit();
    require_close(predictions(*tracked.booster, f), tracked.scores);
}

// INVARIANT: shrunk-cut-is-held-or-refused
// A stored leaf is a float, so a shrunk model holds its cuts only as far back
// as the leaves do: a cut whose rounds have faded past 2^64 against the
// model's last round raises, and every cut nearer than that is still the fit
// of that many rounds. The whole model is right however far it has faded.
TEST_CASE("ModelShrink: a cut the stored leaves no longer hold is refused",
          "[model_shrink][invariant]")
{
    Fixture const f("mse");
    Config        cfg                = config_for("mse", "depthwise",
                                                  {.rate = 1.0F, .mode = "constant", .init = false});
    cfg.booster_config.learning_rate = 0.5F;
    cfg.booster_config.n_iters       = 200;
    Tracked tracked                  = fit_tracking(cfg, f, 200);
    tracked.booster->end_fit();

    require_close(predictions(*tracked.booster, f), tracked.scores);
    require_close(predictions(*tracked.booster, f, 140),
                  predictions(*fit(cfg, f, 140), f));

    std::vector<float> out(k_rows);
    CHECK_THROWS_AS(tracked.booster->predict_at(f.table.view(), out, 1),
                    std::invalid_argument);
    CHECK_THROWS_AS(tracked.booster->predict_at(f.table.view(), out, 135),
                    std::invalid_argument);
    CHECK_NOTHROW(tracked.booster->predict_at(f.table.view(), out, 136));
    std::vector<float> staged(200 * k_rows);
    CHECK_THROWS_WITH(tracked.booster->predict_staged(f.table.view(), staged),
                      Catch::Matchers::ContainsSubstring("faded past 2^64"));
}

TEST_CASE("ModelShrink: a fit that fades past the record's range is refused",
          "[model_shrink][edge]")
{
    Config cfg                       = config_for("mse", "depthwise",
                                                  {.rate = 1.0F, .mode = "constant", .init = false});
    cfg.booster_config.learning_rate = 0.5F;

    SECTION("at construction, from n_iters")
    {
        cfg.booster_config.n_iters = 962;
        CHECK_THROWS_WITH(make_booster(cfg),
                          Catch::Matchers::ContainsSubstring("2^-960"));
        cfg.booster_config.n_iters = 961;
        CHECK_NOTHROW(make_booster(cfg));
    }
    SECTION("at construction, from a patience the kept round cannot outlast")
    {
        cfg.booster_config.early_stopping_rounds = 64;
        CHECK_THROWS_WITH(make_booster(cfg),
                          Catch::Matchers::ContainsSubstring("early_stopping_rounds"));
        cfg.booster_config.early_stopping_rounds = 63;
        CHECK_NOTHROW(make_booster(cfg));
    }
    SECTION("at the round that crosses it, when rounds outrun n_iters")
    {
        ModelShrink shrink{cfg.booster_config};
        for (size_t round = 0; round <= 960; ++round)
        {
            shrink.open_round(round);
        }
        CHECK(shrink.kept().back() == 0x1p-960);
        CHECK_THROWS_AS(shrink.open_round(961), ConfigError);
        CHECK(shrink.kept().size() == 961);
    }
}

TEST_CASE("ModelShrink: a saved shrunk model continues as the unbroken fit does",
          "[model_shrink][fit]")
{
    auto const    init = GENERATE(false, true);
    Fixture const f("mse", 1.0F);
    Config const  cfg      = config_for("mse", "depthwise",
                                        {.rate = 0.5F, .mode = "constant", .init = init});
    auto const    unbroken = fit(cfg, f, 8);

    auto const first = fit(cfg, f, 4);
    auto       loaded =
        io::load_booster_bytes(io::save_booster_bytes(*first, f.mappers, cfg), "");
    for (size_t r = 0; r < 4; ++r)
    {
        loaded.booster->update_one_iter(f.train);
    }
    loaded.booster->end_fit();
    REQUIRE(loaded.booster->n_iters() == 8);

    std::vector<float> const got  = predictions(*loaded.booster, f);
    std::vector<float> const want = predictions(*unbroken, f);
    for (size_t i = 0; i < k_rows; ++i)
    {
        REQUIRE(got[i] == Catch::Approx(want[i]).epsilon(1e-4).margin(1e-4));
    }
}

TEST_CASE("ModelShrink: a device plan declines a shrunk model cut short",
          "[model_shrink][edge]")
{
    Fixture const f("mse");
    Config        cfg    = config_for("mse", "depthwise",
                                      {.rate = 0.5F, .mode = "constant", .init = false});
    auto const    shrunk = fit(cfg, f, 5);
    CHECK(shrunk->device_plan_available(0));
    CHECK(shrunk->device_plan_available(5));
    CHECK(shrunk->device_plan_available(9));
    CHECK_FALSE(shrunk->device_plan_available(4));

    cfg.booster_config.model_shrink_rate = 0.0F;
    CHECK(fit(cfg, f, 5)->device_plan_available(4));
}

TEST_CASE("ModelShrink: a model that never shrank keeps no record",
          "[model_shrink][edge]")
{
    Fixture const f("mse");
    Config const  cfg     = config_for("mse", "depthwise",
                                       {.rate = 0.0F, .mode = "constant", .init = false});
    auto const    booster = fit(cfg, f, 3);
    auto const   &concrete =
        dynamic_cast<Booster<MSEObjective, DepthwiseGrower<>, AllRowsSampler> const &>(
            *booster);
    CHECK(concrete.model_shrink().empty());
    CHECK(concrete.model_shrink().model_scale(2) == 1.0);
}

TEST_CASE("ModelShrink: rounds grown before the record count as unshrunk",
          "[model_shrink][edge]")
{
    Config const cfg = config_for("mse", "depthwise",
                                  {.rate = 1.0F, .mode = "constant", .init = false});
    ModelShrink  shrink{cfg.booster_config};
    CHECK(shrink.open_round(3) == 0.8F);
    CHECK(shrink.kept() ==
          std::vector<double>{1.0, 1.0, 1.0, static_cast<double>(0.8F)});
    CHECK(shrink.model_scale(3) == 1.0);
}

TEST_CASE("ModelShrink: a loaded record must cover the model's rounds",
          "[model_shrink][edge]")
{
    Fixture const f("mse");
    Config const  cfg = config_for("mse", "depthwise",
                                   {.rate = 0.5F, .mode = "constant", .init = false});
    Booster<MSEObjective, DepthwiseGrower<>, AllRowsSampler> booster{cfg};
    booster.update_one_iter(f.train);
    booster.update_one_iter(f.train);
    CHECK_THROWS_AS(booster.load_model_shrink({1.0}, 1.0), std::invalid_argument);
    CHECK_THROWS_AS(booster.load_model_shrink({1.0, 0.9}, 0.0), std::invalid_argument);
    CHECK_THROWS_AS(booster.load_model_shrink({1.0, 1.5}, 1.0), std::invalid_argument);
    CHECK_THROWS_AS(booster.load_model_shrink({0.8, 0.9}, 0.9), std::invalid_argument);
    CHECK_THROWS_AS(booster.load_model_shrink({1.0, 0.9}, 2.0), std::invalid_argument);
    CHECK_NOTHROW(booster.load_model_shrink({1.0, 0.9}, 0.9));
}

TEST_CASE("ModelShrink: a setting no fit can honor is refused", "[model_shrink][ctor]")
{
    using Catch::Matchers::ContainsSubstring;
    Config cfg = config_for("mse", "depthwise", {});

    SECTION("an unknown mode")
    {
        cfg.booster_config.model_shrink_mode = "linear";
        CHECK_THROWS_WITH(make_booster(cfg), ContainsSubstring("model_shrink_mode"));
    }
    SECTION("an unknown mode with shrinkage off")
    {
        cfg.booster_config.model_shrink_rate = 0.0F;
        cfg.booster_config.model_shrink_mode = "linear";
        CHECK_THROWS_AS(make_booster(cfg), ConfigError);
    }
    SECTION("a constant factor that is not positive")
    {
        cfg.booster_config.model_shrink_rate = 5.0F;
        CHECK_THROWS_WITH(make_booster(cfg), ContainsSubstring("times learning_rate"));
    }
    SECTION("a decreasing rate of one")
    {
        cfg.booster_config.model_shrink_mode = "decreasing";
        cfg.booster_config.model_shrink_rate = 1.0F;
        CHECK_THROWS_WITH(make_booster(cfg), ContainsSubstring("decreasing mode"));
    }
    SECTION("DART")
    {
        cfg.booster_config.dart_drop_rate = 0.1F;
        CHECK_THROWS_WITH(make_booster(cfg), ContainsSubstring("dart_drop_rate"));
    }
    SECTION("the largest constant rate under the bound fits")
    {
        cfg.booster_config.model_shrink_rate = 4.9F;
        CHECK_NOTHROW(make_booster(cfg));
    }
}

TEST_CASE("ModelShrink: only a shrunk model's file carries the record",
          "[model_shrink][edge]")
{
    Fixture const f("mse");
    auto const    saved = [&](float rate)
    {
        Config const cfg = config_for(
            "mse", "depthwise", {.rate = rate, .mode = "constant", .init = false});
        return nlohmann::json::from_msgpack(
            io::save_booster_bytes(*fit(cfg, f, 3), f.mappers, cfg));
    };

    auto const plain = saved(0.0F);
    CHECK(plain.at("version") == 7);
    CHECK_FALSE(plain.contains("model_shrink"));
    CHECK_FALSE(plain.at("config").at("booster_config").contains("model_shrink_rate"));

    auto const shrunk = saved(0.5F);
    auto const record = shrunk.at("model_shrink");
    CHECK(shrunk.at("version") == 8);
    CHECK(record.at("kept").size() == 3);
    CHECK(record.at("base") == record.at("kept").back());
    CHECK(shrunk.at("config").at("booster_config").at("model_shrink_rate") == 0.5F);
    CHECK_FALSE(shrunk.at("config").at("booster_config").contains("model_shrink_init"));

    auto const refusal = [](nlohmann::json const &root)
    {
        try
        {
            io::load_booster_bytes(nlohmann::json::to_msgpack(root), "");
        }
        catch (std::runtime_error const &error)
        {
            return std::string{error.what()};
        }
        return std::string{};
    };
    auto later       = shrunk;
    later["version"] = 9;
    CHECK(refusal(later) == "model: unsupported format version");

    auto unstamped       = shrunk;
    unstamped["version"] = 7;
    auto stripped        = shrunk;
    stripped.erase("model_shrink");
    for (auto const &root : {unstamped, stripped})
    {
        CHECK(refusal(root) ==
              "model: format version disagrees with the model_shrink record");
    }
}
