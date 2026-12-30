#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <limits>
#include <nlohmann/json.hpp>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/booster.hpp"
#include "bonsai/config/config.hpp"
#include "bonsai/io/model.hpp"
#include "bonsai/objective.hpp"
#include "bonsai/registry/make_booster.hpp"
#include "bonsai/registry/names.hpp"
#include "bonsai/sampler.hpp"
#include "bonsai/typelist.hpp"
#include "bonsai/types.hpp"
#include "test_booster_helpers.hpp"
#include "test_grower_helpers.hpp"

using namespace bonsai;       // NOLINT
using namespace bonsai::test; // NOLINT

namespace
{

std::vector<uint8_t> read_file_bytes(std::string const &path)
{
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>{std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>()};
}

void write_file_bytes(std::string const &path, std::vector<uint8_t> const &bytes)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<char const *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
}

struct TempPath
{
    std::filesystem::path path;
    TempPath()
        : path(std::filesystem::temp_directory_path() /
               (std::string{"bonsai_model_"} +
                std::to_string(std::hash<TempPath const *>{}(this)) + ".msgpack"))
    {
    }
    ~TempPath()
    {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    TempPath(TempPath const &)            = delete;
    TempPath &operator=(TempPath const &) = delete;
    TempPath(TempPath &&)                 = delete;
    TempPath   &operator=(TempPath &&)    = delete;
    std::string str() const
    {
        return path.string();
    }
};

Config tiny_cfg()
{
    Config cfg{};
    cfg.tree_config.min_data_in_leaf = 0;
    cfg.tree_config.min_child_hess   = 0.0F;
    cfg.tree_config.max_depth        = 2;
    cfg.booster_config.learning_rate = 0.3F;
    return cfg;
}

std::vector<float> predictions(IBooster const &booster, RawFeatures const &raw)
{
    std::vector<float> y_hat(raw.n_rows);
    booster.predict(raw.view(), y_hat);
    return y_hat;
}

// Round-trips the saved file through msgpack, hands the JSON root to
// `corrupt`, and rewrites it: the shape of every load-validation case.
template <typename CorruptF>
void rewrite_corrupted(std::string const &path, CorruptF const &corrupt)
{
    auto root = nlohmann::json::from_msgpack(read_file_bytes(path));
    corrupt(root);
    write_file_bytes(path, nlohmann::json::to_msgpack(root));
}

// Saves the booster, corrupts the file, and requires the load to refuse it
// with a message naming what is wrong.
template <typename CorruptF>
void require_load_refuses(IBooster const &booster, BinMappers const &mappers,
                          Config const &cfg, CorruptF const &corrupt,
                          std::string const &message)
{
    TempPath const tmp;
    io::save_booster(booster, tmp.str(), mappers, cfg);
    rewrite_corrupted(tmp.str(), corrupt);
    REQUIRE_THROWS_WITH(io::load_booster(tmp.str()),
                        Catch::Matchers::ContainsSubstring(message));
}

} // namespace

TEMPLATE_LIST_TEST_CASE("ModelIo: save -> load -> predict reproduces predictions",
                        "[model_io][smoke]", DispatchCombos)
{
    skip_without_cuda<type_at_t<1, TestType>>();
    using O                            = type_at_t<0, TestType>;
    using G                            = type_at_t<1, TestType>;
    using S                            = type_at_t<2, TestType>;
    auto const [mappers, train, batch] = build(batch_for<O>());
    RawFeatures const raw              = to_raw(batch);

    Config cfg                  = tiny_cfg();
    cfg.dispatch.objective_name = std::string{impl_name<O>::value};
    cfg.dispatch.grower_name    = std::string{impl_name<G>::value};
    cfg.dispatch.sampler_name   = std::string{impl_name<S>::value};
    auto booster                = make_booster(cfg);
    for (int i = 0; i < 5; ++i)
    {
        booster->update_one_iter(train);
    }

    auto const y_before = predictions(*booster, raw);

    TempPath const tmp;
    io::save_booster(*booster, tmp.str(), mappers, cfg);

    auto loaded = io::load_booster(tmp.str());

    REQUIRE(loaded.booster != nullptr);
    REQUIRE(loaded.cfg == cfg);
    REQUIRE(loaded.mappers.size() == mappers.size());
    REQUIRE(loaded.booster->n_iters() == 5);

    auto const y_after = predictions(*loaded.booster, raw);

    for (size_t i = 0; i < y_before.size(); ++i)
    {
        // Bit-equal after round-trip; predictions are deterministic and
        // we stored every float (init_score, learning_rate, leaf values).
        REQUIRE(y_after[i] == y_before[i]);
    }

    // Split gains round-trip too: importance identical on both sides.
    auto const gain_before = booster->feature_importance(ImportanceType::gain);
    auto const gain_after  = loaded.booster->feature_importance(ImportanceType::gain);
    REQUIRE(gain_before == gain_after);
}

TEST_CASE("ModelIo: full Config round-trips via save/load", "[model_io][config]")
{
    // Exercises every leaf-type conversion the Config macros generate
    // (bool, int, unsigned, float, string, vector<int>, vector<string>,
    // optional<float>). If a new leaf type is added to Config without a
    // matching nlohmann conversion, this test fails to compile or round-trip.
    auto const [mappers, train, batch] = build(separable_batch());

    Config cfg     = tiny_cfg();
    auto   booster = make_booster(cfg);
    booster->update_one_iter(train);

    // Populate every non-dispatch field with a non-default value.
    // Dispatch fields must keep matching the trained booster.
    cfg.data.train                    = "train.csv";
    cfg.data.valid                    = {"valid_a.csv", "valid_b.csv"};
    cfg.data.test                     = "test.csv";
    cfg.data.format                   = "tsv";
    cfg.data.header                   = false;
    cfg.data.label_column             = 3;
    cfg.data.weight_column            = 7;
    cfg.data.ignore_columns           = {1, 2, 5};
    cfg.bin_mapper.max_bin            = 127;
    cfg.bin_mapper.n_samples          = 50'000;
    cfg.bin_mapper.seed               = 314159;
    cfg.bin_mapper.min_data_in_bin    = 4;
    cfg.tree_config.min_child_hess    = 2.5F;
    cfg.tree_config.min_gain_to_split = 0.1F;
    cfg.tree_config.lambda_l2         = 0.5F;
    cfg.tree_config.max_depth         = 10;
    cfg.tree_config.min_data_in_leaf  = 30;
    cfg.booster_config.n_iters        = 500;
    cfg.booster_config.learning_rate  = 0.1F;
    cfg.booster_config.random_seed    = 7;
    cfg.booster_config.log_intervals  = 10;
    cfg.metrics.fit                   = {"rmse", "mae"};
    cfg.metrics.eval                  = {"rmse"};

    TempPath const tmp;
    io::save_booster(*booster, tmp.str(), mappers, cfg);
    auto const loaded = io::load_booster(tmp.str());
    REQUIRE(loaded.cfg == cfg);
}

// INVARIANT: device-id-not-persisted
// A saved model names no device: parallel.device_id is a property of the
// machine that trained it, and a model loaded elsewhere places itself under
// the loader's config. The writer skips the leaf and the loader ignores it,
// so a file carries no "device_id" key and a load reads the default.
TEST_CASE("ModelIo: a saved model carries no device id", "[model_io][config]")
{
    auto const [mappers, train, batch] = build(separable_batch());

    Config cfg     = tiny_cfg();
    auto   booster = make_booster(cfg);
    booster->update_one_iter(train);
    cfg.parallel.device_id = 3;

    TempPath const tmp;
    io::save_booster(*booster, tmp.str(), mappers, cfg);

    auto const        bytes = read_file_bytes(tmp.str());
    std::string const text(bytes.begin(), bytes.end());
    CHECK(text.find("device_id") == std::string::npos);
    CHECK(text.find("n_threads") != std::string::npos);

    auto const loaded = io::load_booster(tmp.str());
    CHECK(loaded.cfg.parallel.device_id == ParallelConfig{}.device_id);
    cfg.parallel.device_id = ParallelConfig{}.device_id;
    CHECK(loaded.cfg == cfg);
}

// INVARIANT: generator-key-only-for-a-counter-draw
// sampler.generator is written for a bernoulli model drawn by counter and for
// nothing else. Every model written before the knob drew with mt19937 and has
// no key, so a missing key loads as mt19937, a refit under mt19937 writes the
// bytes that model had, and a model of any other sampler never carries a key
// its fit did not read, whatever the config stated: under mt19937 every
// model file is the one the releases before the knob wrote.
TEST_CASE("ModelIo: the generator key is written for a counter draw only",
          "[model_io][config]")
{
    auto const [mappers, train, batch] = build(separable_batch());
    auto const saved_text              = [&](Config const &cfg)
    {
        auto booster = make_booster(cfg);
        booster->update_one_iter(train);
        auto const bytes = io::save_booster_bytes(*booster, mappers, cfg);
        return std::pair{std::string(bytes.begin(), bytes.end()),
                         io::load_booster_bytes(bytes).cfg.sampler.generator};
    };
    Config cfg                = tiny_cfg();
    cfg.dispatch.sampler_name = "bernoulli";
    cfg.sampler.subsample     = 0.8F;

    SECTION("a counter draw names its generator")
    {
        auto const [text, loaded] = saved_text(cfg);
        CHECK(text.find("generator") != std::string::npos);
        CHECK(loaded == "philox");
    }
    SECTION("an mt19937 draw is the file with no key")
    {
        cfg.sampler.generator     = "mt19937";
        auto const [text, loaded] = saved_text(cfg);
        CHECK(text.find("generator") == std::string::npos);
        CHECK(loaded == "mt19937");
    }
    SECTION("a sampler that does not read the knob writes none")
    {
        cfg.dispatch.sampler_name = "all_rows";
        cfg.sampler.generator     = "mt19937";
        auto const [text, loaded] = saved_text(cfg);
        CHECK(text.find("generator") == std::string::npos);
        CHECK(loaded == SamplerConfig{}.generator);
    }
}

// INVARIANT: mvs-reg-key-only-when-stated
// sampler.mvs_reg is written when a config states one and left out at its
// default, the value derived from the gradients, so a model of any sampler
// fit without the knob is the file the releases before the knob wrote, and a
// file without the key loads as derived.
TEST_CASE("ModelIo: the mvs_reg key is written only when it is stated",
          "[model_io][config]")
{
    auto const [mappers, train, batch] = build(separable_batch());
    Config cfg                         = tiny_cfg();
    cfg.dispatch.sampler_name          = "mvs";
    cfg.sampler.subsample              = 0.8F;
    auto const saved_text              = [&]
    {
        auto booster = make_booster(cfg);
        booster->update_one_iter(train);
        auto const bytes = io::save_booster_bytes(*booster, mappers, cfg);
        return std::pair{std::string(bytes.begin(), bytes.end()),
                         io::load_booster_bytes(bytes).cfg.sampler.mvs_reg};
    };

    SECTION("the derived value writes no key")
    {
        auto const [text, loaded] = saved_text();
        CHECK(text.find("mvs_reg") == std::string::npos);
        CHECK(loaded == MvsSampler::k_reg_from_gradients);
    }
    SECTION("a stated value is written and read back")
    {
        cfg.sampler.mvs_reg       = 0.25F;
        auto const [text, loaded] = saved_text();
        CHECK(text.find("mvs_reg") != std::string::npos);
        CHECK(loaded == 0.25F);
    }
}

TEST_CASE("ModelIo: committed v7 fixtures re-save byte-identically",
          "[model_io][fixture]")
{
    // Persistence byte-proof. Each fixture was written by the format-v7
    // serializer and committed before the config serializers moved to the
    // section descriptors. load -> save must reproduce the exact bytes:
    // nlohmann sorts object keys, so byte equality is key-set equality. A
    // mismatch here means the persisted JSON key set changed. The regressor
    // covers the single-booster path (init_score); the softmax model covers
    // MulticlassBooster (init_scores).
    for (auto const *name :
         {"fixture_v7_regressor.bonsai", "fixture_v7_softmax.bonsai"})
    {
        CAPTURE(name);
        auto const path     = std::string{BONSAI_TESTS_DATA_DIR} + "/" + name;
        auto const original = read_file_bytes(path);
        REQUIRE_FALSE(original.empty());

        auto loaded = io::load_booster(path);
        REQUIRE(loaded.booster != nullptr);

        TempPath const tmp;
        io::save_booster(*loaded.booster, tmp.str(), loaded.mappers, loaded.cfg);
        auto const resaved = read_file_bytes(tmp.str());

        REQUIRE(resaved == original);
    }
}

TEST_CASE("ModelIo: bad magic throws", "[model_io][edge]")
{
    TempPath const tmp;
    {
        FILE *fp = std::fopen(tmp.str().c_str(), "wb");
        REQUIRE(fp != nullptr);
        char const garbage[] = "not-a-bonsai-model";
        std::fwrite(garbage, 1, sizeof(garbage), fp);
        std::fclose(fp);
    }
    REQUIRE_THROWS(io::load_booster(tmp.str()));
}

TEST_CASE("ModelIo: a multiclass tree count off the class grid refuses to load",
          "[model_io][edge]")
{
    auto const src = std::string{BONSAI_TESTS_DATA_DIR} + "/fixture_v7_softmax.bonsai";
    TempPath const tmp;
    write_file_bytes(tmp.str(), read_file_bytes(src));
    rewrite_corrupted(tmp.str(), [](nlohmann::json &root)
                      { root["trees"].push_back(root["trees"].back()); });
    REQUIRE_THROWS_WITH(
        io::load_booster(tmp.str()),
        Catch::Matchers::ContainsSubstring("multiple of the output count"));
}

TEST_CASE("ModelIo: corrupt tree shapes refuse to load", "[model_io][edge]")
{
    auto const [mappers, train, batch] = build(batch_for<MSEObjective>());
    Config const cfg                   = tiny_cfg();

    Booster<MSEObjective, DepthwiseGrower<CpuHistogramEngine>, AllRowsSampler> booster{
        cfg};
    booster.update_one_iter(train);
    auto const load_refuses = [&](auto const &corrupt, char const *message)
    { require_load_refuses(booster, mappers, cfg, corrupt, message); };

    SECTION("dense node link out of range")
    {
        load_refuses(
            [](nlohmann::json &root)
            {
                auto &node         = root["trees"][0]["nodes"][0];
                node["feature_id"] = 0;
                node["left"]       = 1U << 20;
            },
            "point forward");
    }

    SECTION("a dense tree with no nodes is refused")
    {
        load_refuses([](nlohmann::json &root)
                     { root["trees"][0]["nodes"] = nlohmann::json::array(); },
                     "no nodes");
    }

    SECTION("dense depth beyond the node count")
    {
        load_refuses([](nlohmann::json &root) { root["trees"][0]["depth"] = 1U << 20; },
                     "node count");
    }

    SECTION("a depth disagreeing with the stored structure is refused")
    {
        load_refuses([](nlohmann::json &root) { root["trees"][0]["depth"] = 0; },
                     "disagrees");
    }

    SECTION("a NaN threshold is refused")
    {
        load_refuses(
            [](nlohmann::json &root)
            {
                auto &node                 = root["trees"][0]["nodes"][0];
                node["feature_id"]         = 0;
                node["left"]               = 1;
                node["right"]              = 2;
                node["threshold_or_value"] = std::numeric_limits<double>::quiet_NaN();
            },
            "not a number");
    }

    SECTION("an empty covers array loads but pred_contribs refuses")
    {
        TempPath const tmp;
        io::save_booster(booster, tmp.str(), mappers, cfg);
        rewrite_corrupted(tmp.str(), [](nlohmann::json &root)
                          { root["trees"][0]["covers"] = nlohmann::json::array(); });
        auto const          loaded = io::load_booster(tmp.str());
        std::vector<float>  x(loaded.mappers.size(), 0.5F);
        std::vector<double> contribs(loaded.mappers.size() + 1);
        REQUIRE_THROWS_WITH(
            loaded.booster->pred_contribs(features_view{x.data(), 1, x.size()},
                                          contribs, loaded.mappers.size()),
            Catch::Matchers::ContainsSubstring("covers"));
    }

    SECTION("a DAG smuggled through forward links is refused")
    {
        load_refuses(
            [](nlohmann::json &root)
            {
                auto &nodes = root["trees"][0]["nodes"];
                if (nodes.size() >= 3)
                {
                    nodes[0]["feature_id"] = 0;
                    nodes[0]["left"]       = 1;
                    nodes[0]["right"]      = 1;
                }
            },
            "form a tree");
    }

    SECTION("empty mapper cuts are refused")
    {
        load_refuses([](nlohmann::json &root)
                     { root["bin_mappers"][0]["cuts"] = nlohmann::json::array(); },
                     "cuts");
    }

    SECTION("a scalar in place of the mapper cuts is refused")
    {
        load_refuses([](nlohmann::json &root) { root["bin_mappers"][0]["cuts"] = 1.5; },
                     "array");
    }

    SECTION("a covers array shorter than the nodes is refused")
    {
        load_refuses([](nlohmann::json &root)
                     { root["trees"][0]["covers"] = {1.0, 2.0}; }, "covers length");
    }

    SECTION("a backward link cannot smuggle a cycle")
    {
        load_refuses(
            [](nlohmann::json &root)
            {
                auto &node         = root["trees"][0]["nodes"][0];
                node["feature_id"] = 0;
                node["left"]       = 0;
            },
            "point forward");
    }

    SECTION("a split naming a missing feature is refused")
    {
        load_refuses(
            [](nlohmann::json &root)
            {
                auto &node         = root["trees"][0]["nodes"][0];
                node["feature_id"] = 400000000;
                node["left"]       = 1;
                node["right"]      = 2;
            },
            "feature the model lacks");
    }

    SECTION("oblivious leaf table disagrees with its depth")
    {
        Config lvl_cfg               = cfg;
        lvl_cfg.dispatch.grower_name = "levelwise";
        Booster<MSEObjective,
                ObliviousGrower<CpuHistogramEngine, HistogramLevelSplitFinder>,
                AllRowsSampler>
            oblivious{lvl_cfg};
        oblivious.update_one_iter(train);
        require_load_refuses(
            oblivious, mappers, lvl_cfg, [](nlohmann::json &root)
            { root["trees"][0]["leaves"].erase(0); }, "disagrees");
    }
}

TEST_CASE("ModelIo: a leaf budget that cannot bind saves, loads and keeps training",
          "[model_io][edge]")
{
    // INVARIANT: leaf-budget-route-round-trips
    // The saved config carries "leafwise" as written; the load resolves the
    // same triple the save did (the host leaf plane, or the device's
    // depthwise one on CUDA), so the bytes round-trip and the loaded booster
    // continues on the same plane.
    auto const [mappers, train, batch] = build(batch_for<MSEObjective>());
    RawFeatures const raw              = to_raw(batch);

    Config cfg                 = tiny_cfg();
    cfg.dispatch.grower_name   = "leafwise";
    cfg.tree_config.max_leaves = 1U << cfg.tree_config.max_depth;
    auto booster               = make_booster(cfg);
    for (int i = 0; i < 3; ++i)
    {
        booster->update_one_iter(train);
    }
    auto const y_before = predictions(*booster, raw);

    TempPath const tmp;
    io::save_booster(*booster, tmp.str(), mappers, cfg);
    auto loaded = io::load_booster(tmp.str());
    REQUIRE(loaded.cfg == cfg);
    REQUIRE(loaded.cfg.dispatch.grower_name == "leafwise");
    REQUIRE(loaded.booster->n_iters() == 3);
    REQUIRE(predictions(*loaded.booster, raw) == y_before);

    loaded.booster->update_one_iter(train);
    booster->update_one_iter(train);
    REQUIRE(loaded.booster->n_iters() == 4);
    REQUIRE(predictions(*loaded.booster, raw) == predictions(*booster, raw));
}
