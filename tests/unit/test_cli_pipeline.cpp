#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "bonsai/cli/pipeline.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/config/errors.hpp"
#include "bonsai/config/sections/all.hpp"
#include "bonsai/io/model.hpp"

using namespace bonsai;      // NOLINT
using namespace bonsai::cli; // NOLINT

namespace
{

std::string const k_tiny_path = std::string{BONSAI_TESTS_DATA_DIR} + "/tiny.csv";

// One feature, `reps` rows per class, class c at c + 0.1 + rep / 100, so the
// classes separate on f1. `tail` follows the rows verbatim.
void write_separable_classes(std::filesystem::path const &path, int n_classes, int reps,
                             std::string_view tail = {})
{
    std::ofstream out(path);
    out << "label,f1\n";
    for (int rep = 0; rep < reps; ++rep)
    {
        for (int label = 0; label < n_classes; ++label)
        {
            out << label << "," << label + 0.1 + rep * 0.01 << "\n";
        }
    }
    out << tail;
}

Config make_tiny_config()
{
    Config cfg;
    cfg.data.train             = k_tiny_path;
    cfg.bin_mapper.max_bin     = 8;
    cfg.bin_mapper.n_samples   = 100;
    cfg.booster_config.n_iters = 5;
    return cfg;
}

} // namespace

TEST_CASE("load_train_from_csv: tiny.csv yields N rows and non-empty mappers",
          "[cli_pipeline][load]")
{
    auto const cfg    = make_tiny_config();
    auto const loaded = load_train_from_csv(cfg, cfg.data.train);

    CHECK(loaded.train.dataset.plane_n_rows() == 4);
    CHECK(loaded.train.dataset.n_features() > 0);
    CHECK(loaded.mappers.size() > 0);
}

TEST_CASE("train_with_progress: a train-only fit runs every configured round",
          "[cli_pipeline][train]")
{
    auto const cfg    = make_tiny_config();
    auto const loaded = load_train_from_csv(cfg, cfg.data.train);

    auto const booster = train_with_progress(cfg, loaded.train);
    CHECK(booster->n_iters() == cfg.booster_config.n_iters);
}

TEST_CASE("train_with_progress: a zero-round fit predicts the init score",
          "[cli_pipeline][train][edge]")
{
    auto cfg                   = make_tiny_config();
    cfg.booster_config.n_iters = 0;
    auto const loaded          = load_train_and_validation_from_csv(cfg);

    auto const         booster = train_with_progress(cfg, loaded.train);
    std::vector<float> preds(loaded.train.features.n_rows);
    REQUIRE(!preds.empty());
    booster->predict(loaded.train.features.view(), preds);
    CHECK(booster->n_iters() == 0);
    for (float const p : preds)
    {
        CHECK(p == Catch::Approx(2.0F));
    }
}

TEST_CASE("train_with_progress: monotone constraints past the feature count are "
          "refused",
          "[cli_pipeline][fit][edge]")
{
    auto       cfg                       = make_tiny_config();
    auto const loaded                    = load_train_from_csv(cfg, cfg.data.train);
    cfg.tree_config.monotone_constraints = {1, 0, 0, -1};
    REQUIRE_THROWS_WITH(train_with_progress(cfg, loaded.train),
                        Catch::Matchers::ContainsSubstring(
                            "tree.monotone_constraints lists 4 directions but the "
                            "training data has 3 features"));
    cfg.tree_config.monotone_constraints = {1, 0, -1};
    CHECK_NOTHROW(train_with_progress(cfg, loaded.train));
}

TEST_CASE("LabeledData: a binned set reads its labels from the Dataset",
          "[cli_pipeline][edge]")
{
    auto cfg          = make_tiny_config();
    cfg.data.valid    = {k_tiny_path};
    auto const loaded = load_train_and_validation_from_csv(cfg);

    SECTION("a binned set holds no second copy")
    {
        CHECK(loaded.train.labels.empty());
        CHECK(loaded.train.plane_labels().data() ==
              loaded.train.dataset.labels().data());
        CHECK(loaded.train.plane_labels().size() == 4);
    }
    SECTION("a set that arrives unbinned reads the labels it came with")
    {
        auto const &validation = loaded.validation.value();
        REQUIRE(validation.dataset.plane_n_rows() == 0);
        CHECK(validation.plane_labels().data() == validation.labels.data());
        CHECK(validation.plane_labels().size() == 4);
    }
}

TEST_CASE("score_csv: returns one raw score per row", "[cli_pipeline][score]")
{
    auto const cfg     = make_tiny_config();
    auto const loaded  = load_train_from_csv(cfg, cfg.data.train);
    auto const booster = train_with_progress(cfg, loaded.train);

    auto const scored =
        score_csv(*booster, cfg.data.train, cfg.data, loaded.mappers.size());
    CHECK(scored.raw_scores.size() == 4);
}

TEST_CASE("score_csv: a CSV of the wrong width is refused before predict",
          "[cli_pipeline][score][edge]")
{
    auto const cfg     = make_tiny_config();
    auto const loaded  = load_train_from_csv(cfg, cfg.data.train);
    auto const booster = train_with_progress(cfg, loaded.train);

    REQUIRE_THROWS_WITH(
        score_csv(*booster, cfg.data.train, cfg.data, loaded.mappers.size() + 1),
        Catch::Matchers::ContainsSubstring("columns must match"));
}

TEST_CASE("score_and_label_csv: labels match the CSV's label column",
          "[cli_pipeline][score]")
{
    auto const cfg     = make_tiny_config();
    auto const loaded  = load_train_from_csv(cfg, cfg.data.train);
    auto const booster = train_with_progress(cfg, loaded.train);

    auto const sl =
        score_and_label_csv(*booster, cfg.data.train, cfg.data, loaded.mappers.size());
    REQUIRE(sl.raw_scores.size() == 4);
    REQUIRE(sl.labels.size() == 4);
    CHECK(sl.labels[0] == Catch::Approx(0.5F));
    CHECK(sl.labels[1] == Catch::Approx(1.5F));
    CHECK(sl.labels[2] == Catch::Approx(2.5F));
    CHECK(sl.labels[3] == Catch::Approx(3.5F));
}

// INVARIANT: warm-start-holds-the-generator-only-where-the-sampler-reads-it
// A model file carries sampler.generator only for a sampler that reads it, so
// a model of any other sampler loads the default whatever its fit stated.
// The warm start must not hold that against an invocation that restates the
// fit's own config, or a shared config that pins mt19937 could fit a model
// and then be refused when it continues it. On a bernoulli model the
// generator is the model's, and a disagreement is refused like any other.
TEST_CASE("reconcile_warm_start: the generator is the model's only under a sampler "
          "that reads it",
          "[cli_pipeline][edge]")
{
    Config stated;
    stated.sampler.generator = "mt19937";
    std::vector<std::string> const keys{"sampler.generator"};

    SECTION("a sampler that does not read it takes any stated generator")
    {
        Config loaded;
        loaded.dispatch.sampler_name = "goss";
        stated.dispatch.sampler_name = "goss";
        auto const merged            = reconcile_warm_start(stated, loaded, keys);
        CHECK(merged.sampler.generator == loaded.sampler.generator);
    }
    SECTION("a bernoulli model refuses another generator and passes its own")
    {
        Config loaded;
        loaded.dispatch.sampler_name = "bernoulli";
        stated.dispatch.sampler_name = "bernoulli";
        CHECK_THROWS_WITH(reconcile_warm_start(stated, loaded, keys),
                          Catch::Matchers::ContainsSubstring("sampler.generator"));
        loaded.sampler.generator = "mt19937";
        CHECK(reconcile_warm_start(stated, loaded, keys).sampler.generator ==
              "mt19937");
    }
    SECTION("a bernoulli model's generator is inherited when none is stated")
    {
        Config loaded;
        loaded.dispatch.sampler_name = "bernoulli";
        loaded.sampler.generator     = "mt19937";
        CHECK(reconcile_warm_start(Config{}, loaded).sampler.generator == "mt19937");
    }
}

TEST_CASE("reconcile_warm_start: inherits the loaded dispatch, refuses a "
          "disagreement",
          "[cli_pipeline][ctor][edge]")
{
    Config loaded;
    loaded.dispatch.objective_name = "softmax";
    loaded.objective.n_classes     = 5;

    SECTION("default fields inherit the loaded model's")
    {
        auto const merged = reconcile_warm_start(Config{}, loaded);
        CHECK(merged.dispatch == loaded.dispatch);
        CHECK(merged.objective == loaded.objective);
    }
    SECTION("restating the model's own values passes")
    {
        Config restated;
        restated.dispatch.objective_name = "softmax";
        restated.objective.n_classes     = 5;
        auto const merged =
            reconcile_warm_start(restated, loaded, {"dispatch.objective_name"});
        CHECK(merged.dispatch == loaded.dispatch);
    }
    SECTION("an unnamed non-default field refuses")
    {
        Config wrong;
        wrong.dispatch.objective_name = "logloss";
        REQUIRE_THROWS_WITH(
            reconcile_warm_start(wrong, loaded),
            Catch::Matchers::ContainsSubstring("a warm start continues"));
    }
    SECTION("an explicitly named default that disagrees refuses too")
    {
        REQUIRE_THROWS_WITH(
            reconcile_warm_start(Config{}, loaded, {"dispatch.objective_name"}),
            Catch::Matchers::ContainsSubstring("dispatch.objective_name"));
    }
    SECTION("a named field that agrees leaves unnamed fields free to inherit")
    {
        Config partial;
        partial.dispatch.objective_name = "softmax";
        auto const merged =
            reconcile_warm_start(partial, loaded, {"dispatch.objective_name"});
        CHECK(merged.objective.n_classes == 5);
    }
    SECTION("an explicit disagreeing objective refuses")
    {
        Config wrong;
        wrong.dispatch.objective_name = "softmax";
        wrong.objective.n_classes     = 7;
        REQUIRE_THROWS_WITH(
            reconcile_warm_start(wrong, loaded, {"objective.n_classes"}),
            Catch::Matchers::ContainsSubstring("objective.n_classes"));
    }
}

namespace
{

template <typename Visit> void for_each_config_field(Visit visit)
{
    auto const each_field = [&](auto const &section)
    {
        std::apply([&](auto const &...field) { (visit(section, field), ...); },
                   section.fields);
    };
    std::apply([&](auto const &...section) { (each_field(section), ...); },
               config::internal::all_sections);
}

void move_off_default(bool &value)
{
    value = !value;
}

void move_off_default(std::string &value)
{
    value += "_moved";
}

template <typename T>
    requires std::is_arithmetic_v<T>
void move_off_default(T &value)
{
    value = static_cast<T>(value + T{1});
}

void move_off_default(std::vector<int> &value)
{
    value.push_back(1);
}

void move_off_default(std::vector<std::string> &value)
{
    value.emplace_back("0,1");
}

Config every_field_off_default()
{
    Config cfg;
    for_each_config_field([&](auto const &section, auto const &field)
                          { move_off_default((cfg.*(section.sub)).*(field.member)); });
    return cfg;
}

void check_field_by_field(Config const &actual, Config const &expected)
{
    for_each_config_field(
        [&](auto const &section, auto const &field)
        {
            INFO(section.name << "." << field.leaf);
            CHECK((actual.*(section.sub)).*(field.member) ==
                  (expected.*(section.sub)).*(field.member));
        });
}

} // namespace

// INVARIANT: warm-start-config-is-the-models
// A warm start's config is the loaded model's in every field the registry
// holds, except the fit's own: the data, metrics and parallel sections and
// the booster's n_iters, early_stopping_rounds and log_intervals. The
// continuation trains through the loaded booster, and predict applies the
// saved learning rate to every tree, so a field that kept the invocation's
// value would describe a model that was never fit. The fixture moves every
// registered field off its default, so a field the registry gains later is
// held to the same rule without an edit here.
TEST_CASE("reconcile_warm_start: every field outside the fit's own is the model's",
          "[cli_pipeline][ctor][invariant]")
{
    Config const loaded = every_field_off_default();

    SECTION("an invocation at its defaults inherits every model field")
    {
        Config expected                               = loaded;
        expected.data                                 = {};
        expected.metrics                              = {};
        expected.parallel                             = {};
        expected.booster_config.n_iters               = BoosterConfig{}.n_iters;
        expected.booster_config.early_stopping_rounds = 0;
        expected.booster_config.log_intervals         = 0;

        check_field_by_field(reconcile_warm_start(Config{}, loaded), expected);
    }
    SECTION("the fit's own fields stay the invocation's when they differ")
    {
        Config stated                               = loaded;
        stated.data.train                           = "continuation.csv";
        stated.metrics.eval                         = {"mae"};
        stated.parallel.n_threads                   = 3;
        stated.booster_config.n_iters               = 7;
        stated.booster_config.early_stopping_rounds = 5;
        stated.booster_config.log_intervals         = 2;

        auto const merged = reconcile_warm_start(
            stated, loaded,
            {"data.train", "metrics.eval", "parallel.n_threads", "booster.n_iters",
             "booster.early_stopping_rounds", "booster.log_intervals"});
        check_field_by_field(merged, stated);
    }
}

TEST_CASE("reconcile_warm_start: a model field that disagrees is refused by name",
          "[cli_pipeline][ctor][edge]")
{
    using Catch::Matchers::ContainsSubstring;
    Config loaded;
    loaded.tree_config.max_depth            = 4;
    loaded.tree_config.monotone_constraints = {1, -1};

    SECTION("a stated learning rate")
    {
        Config stated                       = loaded;
        stated.booster_config.learning_rate = 0.1F;
        REQUIRE_THROWS_WITH(
            reconcile_warm_start(stated, loaded, {"booster.learning_rate"}),
            ContainsSubstring(
                "booster.learning_rate=0.1 disagrees with the model's 0.05"));
    }
    SECTION("a stated default, shown as a number")
    {
        Config stated                = loaded;
        stated.tree_config.max_depth = TreeConfig{}.max_depth;
        REQUIRE_THROWS_WITH(
            reconcile_warm_start(stated, loaded, {"tree.max_depth"}),
            ContainsSubstring("tree.max_depth=6 disagrees with the model's 4"));
    }
    SECTION("a list, shown whole")
    {
        Config stated                           = loaded;
        stated.tree_config.monotone_constraints = {1, 0};
        REQUIRE_THROWS_WITH(
            reconcile_warm_start(stated, loaded, {"tree.monotone_constraints"}),
            ContainsSubstring("tree.monotone_constraints=[1, 0] disagrees with the "
                              "model's [1, -1]"));
    }
    SECTION("an unstated value off its default")
    {
        Config stated                = loaded;
        stated.tree_config.lambda_l2 = 3.0F;
        REQUIRE_THROWS_WITH(
            reconcile_warm_start(stated, loaded),
            ContainsSubstring("tree.lambda_l2=3 disagrees with the model's 1"));
    }
    SECTION("restating the model's own values passes")
    {
        auto const merged = reconcile_warm_start(
            loaded, loaded, {"tree.max_depth", "tree.monotone_constraints"});
        check_field_by_field(merged, loaded);
    }
}

TEST_CASE("train_with_progress: labels outside the objective's domain are "
          "refused",
          "[cli_pipeline][fit][edge]")
{
    auto       cfg    = make_tiny_config();
    auto const loaded = load_train_and_validation_from_csv(cfg);

    SECTION("logloss refuses a label that is neither 0 nor 1")
    {
        cfg.dispatch.objective_name = "logloss";
        auto train                  = loaded.train;
        train.labels                = {0.0F, 1.0F, 2.0F, 1.0F};
        REQUIRE_THROWS_WITH(
            train_with_progress(cfg, train),
            Catch::Matchers::ContainsSubstring("logloss labels must be 0 or 1"));
    }
    SECTION("softmax refuses a label at or past n_classes")
    {
        cfg.dispatch.objective_name = "softmax";
        cfg.objective.n_classes     = 3;
        auto train                  = loaded.train;
        train.labels                = {0.0F, 1.0F, 2.0F, 3.0F};
        REQUIRE_THROWS_WITH(
            train_with_progress(cfg, train),
            Catch::Matchers::ContainsSubstring("softmax labels must be integers"));
    }
    SECTION("bench's loader is checked too")
    {
        cfg.dispatch.objective_name = "logloss";
        auto const bench_train      = load_train_from_csv(cfg, cfg.data.train);
        REQUIRE_THROWS_WITH(
            train_with_progress(cfg, bench_train.train),
            Catch::Matchers::ContainsSubstring("logloss labels must be 0 or 1"));
    }
    SECTION("softmax refuses a fractional label")
    {
        cfg.dispatch.objective_name = "softmax";
        cfg.objective.n_classes     = 3;
        auto train                  = loaded.train;
        train.labels                = {0.0F, 1.0F, 2.0F, 1.5F};
        REQUIRE_THROWS_WITH(
            train_with_progress(cfg, train),
            Catch::Matchers::ContainsSubstring("softmax labels must be integers"));
    }
}

TEST_CASE("train_with_progress: validation labels outside the objective's domain "
          "are refused",
          "[cli_pipeline][fit][edge][nan]")
{
    auto cfg            = make_tiny_config();
    cfg.data.valid      = {k_tiny_path};
    auto const loaded   = load_train_and_validation_from_csv(cfg);
    auto       validate = loaded.validation.value();

    SECTION("a NaN label is refused under a regression objective")
    {
        validate.labels[1] = std::numeric_limits<float>::quiet_NaN();
        REQUIRE_THROWS_WITH(
            train_with_progress(cfg, loaded.train, std::cref(validate)),
            Catch::Matchers::ContainsSubstring("mse labels must be finite"));
    }
    SECTION("an infinite label is refused")
    {
        cfg.dispatch.objective_name = "huber";
        validate.labels[2]          = std::numeric_limits<float>::infinity();
        REQUIRE_THROWS_WITH(
            train_with_progress(cfg, loaded.train, std::cref(validate)),
            Catch::Matchers::ContainsSubstring("validation labels include inf"));
    }
    SECTION("poisson refuses a negative label")
    {
        cfg.dispatch.objective_name = "poisson";
        validate.labels[0]          = -50.0F;
        REQUIRE_THROWS_WITH(
            train_with_progress(cfg, loaded.train, std::cref(validate)),
            Catch::Matchers::ContainsSubstring("poisson labels must be non-negative"));
    }
    SECTION("finite labels in the domain train")
    {
        cfg.dispatch.objective_name = "poisson";
        CHECK_NOTHROW(train_with_progress(cfg, loaded.train, std::cref(validate)));
    }
}

TEST_CASE("fit: a validation CSV of the wrong width is refused before eval",
          "[cli_pipeline][load][edge]")
{
    auto const narrow = std::string{BONSAI_TESTS_DATA_DIR} + "/_narrow_valid_tmp.csv";
    {
        std::ofstream out{narrow};
        out << "f0,label\n0.1,1.0\n0.2,0.0\n";
    }
    auto cfg       = make_tiny_config();
    cfg.data.valid = {narrow};

    REQUIRE_THROWS_WITH(load_train_and_validation_from_csv(cfg),
                        Catch::Matchers::ContainsSubstring("columns must match"));
    std::remove(narrow.c_str());
}

TEST_CASE("train_with_progress: log_intervals fires the baseline, the period, "
          "and the final tick",
          "[cli_pipeline][train]")
{
    auto cfg                         = make_tiny_config();
    cfg.data.valid                   = {k_tiny_path};
    cfg.booster_config.n_iters       = 7;
    cfg.booster_config.log_intervals = 3;

    auto const          loaded = load_train_and_validation_from_csv(cfg);
    std::vector<size_t> iters;
    std::vector<size_t> valid_widths;
    auto const          on_tick = [&](FitTick const &tick)
    {
        iters.push_back(tick.iter);
        valid_widths.push_back(tick.validation_preds.size());
        CHECK(tick.n_iters == 7);
        CHECK(tick.train_preds.size() == 4);
        CHECK(tick.train_labels.size() == 4);
        CHECK(tick.validation_labels.size() == 4);
    };

    SECTION("with a sink, period is n_iters / log_intervals rounded down")
    {
        train_with_progress(cfg, loaded, on_tick);
        CHECK(iters == std::vector<size_t>{0, 2, 4, 6, 7});
        CHECK(valid_widths == std::vector<size_t>{4, 4, 4, 4, 4});
    }
    SECTION("without a validation set the validation spans are empty")
    {
        std::vector<size_t> widths;
        train_with_progress(cfg, loaded.train, {},
                            [&](FitTick const &tick)
                            {
                                widths.push_back(tick.validation_preds.size() +
                                                 tick.validation_labels.size());
                            });
        CHECK(widths == std::vector<size_t>{0, 0, 0, 0, 0});
    }
    SECTION("log_intervals of zero fires nothing even with a sink")
    {
        cfg.booster_config.log_intervals = 0;
        train_with_progress(cfg, loaded, on_tick);
        CHECK(iters.empty());
    }
}

TEST_CASE("train_with_progress: early stopping truncates to the best iteration",
          "[cli_pipeline][early_stop]")
{
    // Train and validate on the same tiny file: valid loss converges after a
    // couple of trees, so a small patience must stop well before n_iters and
    // the kept model must have best_iter + 1 <= n_iters trees.
    Config cfg;
    cfg.data.train                           = k_tiny_path;
    cfg.data.valid                           = {k_tiny_path};
    cfg.bin_mapper.max_bin                   = 8;
    cfg.bin_mapper.n_samples                 = 100;
    cfg.booster_config.n_iters               = 200;
    cfg.booster_config.learning_rate         = 0.5F;
    cfg.booster_config.early_stopping_rounds = 3;
    cfg.tree_config.min_data_in_leaf         = 0;
    cfg.tree_config.min_child_hess           = 0.0F;

    auto const loaded  = load_train_and_validation_from_csv(cfg);
    auto       booster = train_with_progress(cfg, loaded, {});
    CHECK(booster->n_iters() < 200);

    Config no_es                               = cfg;
    no_es.booster_config.early_stopping_rounds = 0;
    auto const loaded2 = load_train_and_validation_from_csv(no_es);
    auto       full    = train_with_progress(no_es, loaded2, {});
    CHECK(full->n_iters() == 200);
}

TEST_CASE("train_with_progress: a prebinned validation set routes identically",
          "[cli_pipeline][early_stop][eval]")
{
    // A validation set handed over already binned skips the gate and routes
    // in bin space from the first round. Three features at depth 6 never pay
    // for the bin pass at this round count, so the reference arm below is the
    // raw walk, and the two must agree round for round.
    Config cfg;
    cfg.data.train                           = k_tiny_path;
    cfg.data.valid                           = {k_tiny_path};
    cfg.bin_mapper.max_bin                   = 8;
    cfg.bin_mapper.n_samples                 = 100;
    cfg.booster_config.n_iters               = 40;
    cfg.booster_config.learning_rate         = 0.3F;
    cfg.booster_config.early_stopping_rounds = 3;
    cfg.tree_config.min_data_in_leaf         = 0;
    cfg.tree_config.min_child_hess           = 0.0F;

    auto const loaded = load_train_and_validation_from_csv(cfg);
    REQUIRE(loaded.validation.has_value());
    std::vector<float> raw_history;
    auto const raw = train_with_progress(cfg, loaded.train, *loaded.validation, {}, {},
                                         std::ref(raw_history));

    // The same rows, binned once with the training set's own mappers.
    LabeledData prebinned = *loaded.validation;
    prebinned.dataset     = Dataset::bin(prebinned.features.view(), prebinned.labels,
                                         loaded.mappers, cfg.data);
    REQUIRE(prebinned.dataset.bins_are_u8());
    std::vector<float> binned_history;
    auto const binned = train_with_progress(cfg, loaded.train, prebinned, {}, {},
                                            std::ref(binned_history));

    REQUIRE(!raw_history.empty());
    CHECK(binned->n_iters() == raw->n_iters());
    CHECK(binned_history == raw_history);
}

TEST_CASE("train_with_progress: warm start continues a saved model",
          "[cli_pipeline][warm_start]")
{
    Config cfg;
    cfg.data.train                   = k_tiny_path;
    cfg.bin_mapper.max_bin           = 8;
    cfg.bin_mapper.n_samples         = 100;
    cfg.booster_config.n_iters       = 6;
    cfg.booster_config.learning_rate = 0.3F;
    cfg.tree_config.min_data_in_leaf = 0;
    cfg.tree_config.min_child_hess   = 0.0F;

    // Reference: 6 iterations straight through.
    auto const loaded_a = load_train_and_validation_from_csv(cfg);
    auto       straight = train_with_progress(cfg, loaded_a, {});

    // Warm start: 3 iterations, save, reload, 3 more.
    Config half                 = cfg;
    half.booster_config.n_iters = 3;
    auto const loaded_b         = load_train_and_validation_from_csv(half);
    auto       first            = train_with_progress(half, loaded_b, {});
    auto const tmp = std::string{BONSAI_TESTS_DATA_DIR} + "/_warm_start_tmp.msgpack";
    io::save_booster(*first, tmp, loaded_b.mappers, half);

    auto       reloaded = io::load_booster(tmp);
    auto const loaded_c =
        load_train_and_validation_with_mappers(half, std::move(reloaded.mappers));
    auto continued =
        train_with_progress(half, loaded_c, {}, std::move(reloaded.booster));
    std::remove(tmp.c_str());

    REQUIRE(continued->n_iters() == 6);

    // FP grouping differs when scores are rebuilt (sum-then-scale vs
    // incremental), so compare within tolerance, not bytes.
    std::vector<float> ps(loaded_a.train.features.n_rows);
    std::vector<float> pc(loaded_a.train.features.n_rows);
    straight->predict(loaded_a.train.features.view(), ps);
    continued->predict(loaded_a.train.features.view(), pc);
    for (size_t i = 0; i < ps.size(); ++i)
    {
        CHECK(pc[i] == Catch::Approx(ps[i]).margin(1e-4));
    }
}

TEST_CASE("train_with_progress: multiclass early stopping truncates whole rounds",
          "[cli_pipeline][early_stop][multiclass]")
{
    // Three separable classes on one feature; train == valid, so the loss
    // converges after a few rounds and patience must fire well before
    // n_iters. Truncation must keep whole rounds (n_classes trees each).
    auto const dir        = std::filesystem::temp_directory_path();
    auto const train_path = dir / "bonsai_mc_train.csv";
    auto const valid_path = dir / "bonsai_mc_valid.csv";
    write_separable_classes(train_path, 3, 4);
    // One contradictory label: as the model's margins grow, this row's
    // logloss grows with them, so the valid loss eventually rises and
    // patience can fire (a perfectly separable valid set improves
    // monotonically forever under logloss).
    write_separable_classes(valid_path, 3, 1, "1,0.11\n");
    Config cfg;
    cfg.data.train              = train_path.string();
    cfg.data.valid              = {valid_path.string()};
    cfg.dispatch.objective_name = "softmax";
    cfg.objective.n_classes     = 3;
    // Every distinct value gets its own cut, so the classes are
    // bin-separable (stride-2 cuts merge 0.13 and 1.1 into one bin).
    cfg.bin_mapper.max_bin                   = 100;
    cfg.bin_mapper.n_samples                 = 100;
    cfg.booster_config.n_iters               = 60;
    cfg.booster_config.learning_rate         = 0.5F;
    cfg.booster_config.early_stopping_rounds = 3;
    cfg.tree_config.min_data_in_leaf         = 0;
    cfg.tree_config.min_child_hess           = 0.0F;

    auto const loaded  = load_train_and_validation_from_csv(cfg);
    auto       booster = train_with_progress(cfg, loaded, {});
    CHECK(booster->n_iters() < 60);

    // Whole rounds only: the tree count must be a multiple of n_classes
    // (n_iters() reports rounds, so seeing it at all proves the division).
    // The truncated model still separates the three clean valid rows.
    std::vector<float> preds(4);
    booster->predict(loaded.validation->features.view(), preds);
    CHECK(preds[0] == Catch::Approx(0.0F));
    CHECK(preds[1] == Catch::Approx(1.0F));
    CHECK(preds[2] == Catch::Approx(2.0F));

    Config no_es                               = cfg;
    no_es.booster_config.early_stopping_rounds = 0;
    auto const loaded2 = load_train_and_validation_from_csv(no_es);
    auto       full    = train_with_progress(no_es, loaded2, {});
    CHECK(full->n_iters() == 60);
    std::filesystem::remove(train_path);
    std::filesystem::remove(valid_path);
}

TEST_CASE("train_with_progress: early stopping after warm start keeps the "
          "warm rounds",
          "[cli_pipeline][early_stop][warm_start]")
{
    // Train 5 rounds, save, continue with early stopping: the truncated
    // model must keep the 5 warm rounds the best loss was measured on top
    // of. The pre-fix truncate(best_iter + 1) kept only a session-local
    // prefix of the WARM model.
    Config cfg;
    cfg.data.train                   = k_tiny_path;
    cfg.data.valid                   = {k_tiny_path};
    cfg.bin_mapper.max_bin           = 8;
    cfg.bin_mapper.n_samples         = 100;
    cfg.booster_config.n_iters       = 5;
    cfg.booster_config.learning_rate = 0.5F;
    cfg.tree_config.min_data_in_leaf = 0;
    cfg.tree_config.min_child_hess   = 0.0F;

    auto const loaded_a = load_train_and_validation_from_csv(cfg);
    auto       first    = train_with_progress(cfg, loaded_a, {});
    auto const tmp      = std::string{BONSAI_TESTS_DATA_DIR} + "/_warm_es_tmp.msgpack";
    io::save_booster(*first, tmp, loaded_a.mappers, cfg);

    Config more                               = cfg;
    more.booster_config.n_iters               = 200;
    more.booster_config.early_stopping_rounds = 3;
    auto       reloaded                       = io::load_booster(tmp);
    auto const loaded_b =
        load_train_and_validation_with_mappers(more, std::move(reloaded.mappers));
    auto continued =
        train_with_progress(more, loaded_b, {}, std::move(reloaded.booster));
    std::remove(tmp.c_str());

    CHECK(continued->n_iters() >= 5);  // warm rounds survive truncation
    CHECK(continued->n_iters() < 205); // and early stopping did fire
}

TEST_CASE("multiclass warm start keeps the loaded class priors",
          "[cli_pipeline][warm_start][multiclass]")
{
    // Imbalanced classes make the log-prior init distinctly nonzero. After
    // save/load + one continued round, seeding the ES score matrix at the
    // warm round count must reproduce the loaded model's logloss exactly —
    // the pre-fix lazy init zeroed init_scores_, shifting every class base.
    auto const path = std::filesystem::temp_directory_path() / "bonsai_mc_prior.csv";
    write_separable_classes(path, 1, 8, "1,1.1\n2,2.1\n1,1.11\n2,2.11\n");
    Config cfg;
    cfg.data.train                   = path.string();
    cfg.dispatch.objective_name      = "softmax";
    cfg.objective.n_classes          = 3;
    cfg.bin_mapper.max_bin           = 100;
    cfg.bin_mapper.n_samples         = 100;
    cfg.booster_config.n_iters       = 3;
    cfg.tree_config.min_data_in_leaf = 0;
    cfg.tree_config.min_child_hess   = 0.0F;

    auto const loaded_a = load_train_and_validation_from_csv(cfg);
    auto       first    = train_with_progress(cfg, loaded_a, {});
    auto const tmp      = std::string{BONSAI_TESTS_DATA_DIR} + "/_mc_prior_tmp.msgpack";
    io::save_booster(*first, tmp, loaded_a.mappers, cfg);

    auto        reloaded = io::load_booster(tmp);
    auto const &X        = loaded_a.train.features;
    float const loaded_loss =
        reloaded.booster->eval(X.view(), loaded_a.train.plane_labels());

    Config one                 = cfg;
    one.booster_config.n_iters = 1; // one continued round re-runs lazy init
    auto const loaded_b =
        load_train_and_validation_with_mappers(one, std::move(reloaded.mappers));
    auto continued =
        train_with_progress(one, loaded_b, {}, std::move(reloaded.booster));
    std::remove(path.string().c_str());
    std::remove(tmp.c_str());

    // Seed the ES matrix as of the 3 warm rounds: with priors intact this
    // is exactly the loaded model, so the losses match.
    std::vector<float> seeded(X.n_rows * continued->score_width());
    continued->seed_validation_scores(X.view(), seeded, 3);
    float const seeded_loss =
        continued->validation_loss(seeded, loaded_a.train.plane_labels());
    CHECK(seeded_loss == Catch::Approx(loaded_loss).margin(1e-5));
}

// INVARIANT: dart-excludes-early-stopping
// DART and early stopping are incompatible by construction and the
// combination throws rather than silently producing wrong validation
// numbers: DART rescales earlier trees every round, which invalidates the
// incrementally accumulated validation scores early stopping reads.
TEST_CASE("train_with_progress: DART and early stopping refuse to combine",
          "[cli_pipeline][train][ctor][invariant]")
{
    auto cfg          = make_tiny_config();
    cfg.data.valid    = {k_tiny_path};
    auto const loaded = load_train_and_validation_from_csv(cfg);
    REQUIRE(loaded.validation.has_value());

    cfg.booster_config.dart_drop_rate        = 0.1F;
    cfg.booster_config.early_stopping_rounds = 2;
    CHECK_THROWS_AS(train_with_progress(cfg, loaded.train, loaded.validation.value()),
                    ConfigError);

    SECTION("DART alone, with no early stopping, trains")
    {
        cfg.booster_config.early_stopping_rounds = 0;
        CHECK_NOTHROW(
            train_with_progress(cfg, loaded.train, loaded.validation.value()));
    }
}

// INVARIANT: early-stopping-keeps-best-round
// A fit with early stopping returns the rounds up to its best validation
// loss, whether patience fired or the round budget ended first. A model
// that kept the rounds after its best one would not be the model the
// reported best loss was measured on.
TEST_CASE("train_with_progress: early stopping keeps the best round",
          "[cli_pipeline][early_stop][invariant]")
{
    auto const dir        = std::filesystem::temp_directory_path();
    auto const train_path = dir / "bonsai_es_best_train.csv";
    auto const valid_path = dir / "bonsai_es_best_valid.csv";
    write_separable_classes(train_path, 2, 6);
    // Eight rows agree with the training data and the last contradicts it:
    // the eight pull the validation loss down for the first rounds, then the
    // growing margins on the ninth turn it upward.
    write_separable_classes(valid_path, 2, 4, "1,0.11\n");
    uint32_t const n_iters = 40;
    Config         cfg;
    cfg.data.train                   = train_path.string();
    cfg.data.valid                   = {valid_path.string()};
    cfg.dispatch.objective_name      = "logloss";
    cfg.bin_mapper.max_bin           = 100;
    cfg.bin_mapper.n_samples         = 100;
    cfg.booster_config.n_iters       = n_iters;
    cfg.booster_config.learning_rate = 0.1F;
    cfg.tree_config.min_data_in_leaf = 0;
    cfg.tree_config.min_child_hess   = 0.0F;

    auto const kept_and_best = [&](uint32_t patience)
    {
        cfg.booster_config.early_stopping_rounds = patience;
        auto const loaded = load_train_and_validation_from_csv(cfg);
        REQUIRE(loaded.validation.has_value());
        std::vector<float> history;
        auto const booster = train_with_progress(cfg, loaded.train, *loaded.validation,
                                                 {}, {}, std::ref(history));
        auto const best =
            static_cast<size_t>(std::ranges::min_element(history) - history.begin());
        return std::pair{booster->n_iters(), best + 1};
    };

    SECTION("the round budget ends before patience fires")
    {
        auto const [kept, best_rounds] = kept_and_best(n_iters + 1);
        REQUIRE(best_rounds > 1);
        REQUIRE(best_rounds < n_iters);
        CHECK(kept == best_rounds);
    }
    SECTION("patience fires before the round budget ends")
    {
        auto const [kept, best_rounds] = kept_and_best(3);
        REQUIRE(best_rounds > 1);
        REQUIRE(best_rounds + 3 < n_iters);
        CHECK(kept == best_rounds);
    }
    std::filesystem::remove(train_path);
    std::filesystem::remove(valid_path);
}
