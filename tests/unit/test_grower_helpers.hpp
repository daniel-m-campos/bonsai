#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "bonsai/bin_mappers.hpp"
#include "bonsai/booster.hpp"
#include "bonsai/config/bin_mapper_config.hpp"
#include "bonsai/config/tree_config.hpp"
#include "bonsai/cuda/grower.hpp"
#include "bonsai/cuda/histogram_engine.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/grower.hpp"
#include "bonsai/objective.hpp"
#include "bonsai/sampler.hpp"
#include "bonsai/types.hpp"

namespace bonsai::test
{

// A process flag held for one scope: set to "1" or cleared on entry, cleared
// on exit whatever path leaves the scope, so a failing assertion cannot leak
// the flag into the next test.
class ScopedEnv
{
  public:
    ScopedEnv(char const *name, bool set) : name_{name}
    {
        if (set)
        {
            setenv(name_, "1", 1);
        }
        else
        {
            unsetenv(name_);
        }
    }
    ~ScopedEnv()
    {
        unsetenv(name_);
    }
    ScopedEnv(ScopedEnv const &)            = delete;
    ScopedEnv &operator=(ScopedEnv const &) = delete;

  private:
    char const *name_;
};

inline ScopedEnv host_objective(bool forced)
{
    return {"BONSAI_HOST_OBJECTIVE", forced};
}

inline ScopedEnv host_sample(bool forced)
{
    return {"BONSAI_HOST_SAMPLE", forced};
}

// The two width-1 boosters the device suites measure: a dense grower, and the
// levelwise one that reaches the same kernels through its plan input's dense
// equivalents.
using MseBooster =
    Booster<MSEObjective, DepthwiseGrower<CpuHistogramEngine>, AllRowsSampler>;
using ObliviousMseBooster =
    Booster<MSEObjective, ObliviousGrower<CpuHistogramEngine>, AllRowsSampler>;

// Uniform [0, 1) features with a weighted-sum label, and one NaN every 7th row
// of the last column so the device suites meet a populated missing bin beside
// the ordinary comparison. The seed is the caller's so two suites drawing the
// same shape do not train on the same rows.
inline detail::ColumnBatch random_batch(size_t n, size_t nf, uint32_t seed)
{
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    detail::ColumnBatch                   batch;
    batch.features.assign(nf, std::vector<float>(n));
    batch.feature_names.resize(nf);
    batch.labels.assign(n, 0.0F);
    for (size_t j = 0; j < nf; ++j)
    {
        batch.feature_names[j] = "f" + std::to_string(j);
    }
    for (size_t r = 0; r < n; ++r)
    {
        float s = 0.0F;
        for (size_t j = 0; j < nf; ++j)
        {
            float const v        = u(rng);
            batch.features[j][r] = (j == nf - 1 && r % 7 == 0)
                                       ? std::numeric_limits<float>::quiet_NaN()
                                       : v;
            s += v * static_cast<float>(j + 1);
        }
        batch.labels[r] = s;
    }
    return batch;
}

// Skips the running test case on a host or build with no usable CUDA
// device, under the reason the case gives.
inline void skip_without_cuda(char const *reason)
{
    if (!cuda_available())
    {
        SKIP(reason);
    }
}

// Skips the running test case when the grower under test needs a CUDA
// device this host (or build) doesn't have. No-op for CPU growers, so
// TEMPLATE_LIST cases over the full registry stay unconditional.
template <typename GrowerT> void skip_without_cuda()
{
    if constexpr (std::same_as<typename GrowerT::Engine, CudaHistogramEngine>)
    {
        skip_without_cuda("cuda grower needs a usable CUDA device");
    }
}

template <typename TreeT>
inline float predict_one(TreeT const &tree, std::vector<float> row)
{
    std::array<float, 1> out{};
    tree.predict(features_view{row.data(), 1, row.size()}, floats_out{out});
    return out[0];
}

struct Built
{
    BinMappers          mappers;
    Dataset             ds;
    detail::ColumnBatch batch; // retained so ingest tests can re-bin the raw
};

inline Built build(detail::ColumnBatch batch, BinMapperConfig const &bins = {})
{
    BinMappers mappers = BinMappers::fit(batch, bins);
    Dataset    ds      = Dataset::bin(batch, mappers, {});
    return Built{
        .mappers = std::move(mappers), .ds = std::move(ds), .batch = std::move(batch)};
}

inline std::vector<row_id_t> iota_rows(size_t n)
{
    std::vector<row_id_t> v(n);
    for (row_id_t i = 0; i < n; ++i)
    {
        v[i] = i;
    }
    return v;
}

// `rows` of `ds` under every feature, as the dataset of their own select gives.
inline Dataset select_rows(Dataset const &ds, std::vector<row_id_t> const &rows)
{
    std::vector<feature_id_t> every_feature(ds.n_features());
    std::iota(every_feature.begin(), every_feature.end(), feature_id_t{0});
    return ds.select(rows, every_feature);
}

struct ScenarioInputs
{
    Built                 built;
    std::vector<float>    grad;
    std::vector<float>    hess;
    std::vector<row_id_t> rows;
};

// A fit's inputs from raw columns and one gradient per row: labels of zero,
// unit hessians, every row in play, and features named "a", "b", ... in order.
inline ScenarioInputs scenario(std::vector<std::vector<float>> features,
                               std::vector<float>              grad)
{
    size_t const        n = grad.size();
    detail::ColumnBatch batch{
        .features      = std::move(features),
        .labels        = std::vector<float>(n, 0.0F),
        .weights       = {},
        .feature_names = {},
    };
    for (size_t j = 0; j < batch.features.size(); ++j)
    {
        batch.feature_names.emplace_back(1, static_cast<char>('a' + j));
    }
    return ScenarioInputs{
        .built = build(std::move(batch)),
        .grad  = std::move(grad),
        .hess  = std::vector<float>(n, 1.0F),
        .rows  = iota_rows(n),
    };
}

// One feature, four rows: a midpoint split cleanly separates the two halves.
inline ScenarioInputs separable_4row()
{
    return scenario({{0.0F, 0.1F, 0.9F, 1.0F}}, {-1.0F, -1.0F, +1.0F, +1.0F});
}

// One feature, three rows, a uniform gradient: no cut has positive gain.
inline ScenarioInputs uniform_3row()
{
    return scenario({{0.0F, 0.5F, 1.0F}}, std::vector<float>(3, 1.0F));
}

// Two-row scaffold for max_depth=0 tests.
inline ScenarioInputs two_value_pair()
{
    return scenario({{0.0F, 1.0F}}, {-1.0F, +1.0F});
}

// Two features, eight rows, two rows per (f0, f1) quadrant: rows 0,1 are
// (lo,lo), rows 2,3 (lo,hi), rows 4,5 (hi,lo), rows 6,7 (hi,hi). f1 wins the
// root (sums of 11 either side, f0's contributions canceling) and each f1
// child then has an equal-gain f0 split, so a leaf budget meets the
// tie-break. Every value is distinct so the binner gives each its own bin.
inline ScenarioInputs quadrant_8row()
{
    return scenario({{0.0F, 0.1F, 0.2F, 0.3F, 1.0F, 1.1F, 1.2F, 1.3F},
                     {0.0F, 0.1F, 1.0F, 1.1F, 0.2F, 0.3F, 1.2F, 1.3F}},
                    {-0.5F, -0.5F, +0.5F, +0.5F, -5.0F, -5.0F, +5.0F, +5.0F});
}

// One feature in three groups of three rows whose gradients swing down then
// up (-1, +2, -2), so the unconstrained tree is not monotone in the feature.
inline ScenarioInputs thirds_9row()
{
    return scenario({{0.0F, 0.1F, 0.2F, 1.0F, 1.1F, 1.2F, 2.0F, 2.1F, 2.2F}},
                    {-1.0F, -1.0F, -1.0F, +2.0F, +2.0F, +2.0F, -2.0F, -2.0F, -2.0F});
}

// One feature, eight rows. The root splits between rows 3 and 4. The left
// half's gradient is uniform (-5), so no cut there has positive gain and it
// stays a leaf; the right half (-1,-1,+1,+1) splits between rows 5 and 6.
inline ScenarioInputs half_uniform_8row()
{
    return scenario({{0.0F, 0.1F, 0.2F, 0.3F, 1.0F, 1.1F, 1.2F, 1.3F}},
                    {-5.0F, -5.0F, -5.0F, -5.0F, -1.0F, -1.0F, +1.0F, +1.0F});
}

// The config the small fixtures grow under: no hessian floor and no row
// floor, so a few rows can split down to max_depth.
inline TreeConfig config_of_depth(uint8_t  max_depth,
                                  uint32_t max_leaves = TreeConfig{}.max_leaves)
{
    return TreeConfig{.min_child_hess   = 0.0F,
                      .lambda_l2        = 1.0F,
                      .max_depth        = max_depth,
                      .min_data_in_leaf = 0,
                      .max_leaves       = max_leaves};
}

template <typename GrowerT>
auto grow_on(TreeConfig const &cfg, ScenarioInputs const &in)
{
    GrowerT grower{cfg};
    return grower.grow(in.built.ds, in.grad, in.hess, in.rows);
}

// A root that never split: one leaf at depth 0, predicting `value`.
template <typename TreeT> void check_single_leaf(TreeT const &tree, float value)
{
    CHECK(tree.params().n_leaves == 1);
    CHECK(tree.params().depth == 0);
    CHECK(predict_one(tree, std::vector<float>{0.5F}) == value);
}

// separable_4row split once at the midpoint. Left rows (grad -1) give
// -(-2)/(2+1) = +2/3, right rows (grad +1) give -(+2)/(2+1) = -2/3.
template <typename TreeT> void check_separable_halves(TreeT const &tree)
{
    CHECK(tree.params().n_leaves == 2);
    CHECK(tree.params().depth == 1);
    CHECK(predict_one(tree, std::vector<float>{0.0F}) ==
          Catch::Approx(2.0F / 3.0F).epsilon(1e-5));
    CHECK(predict_one(tree, std::vector<float>{1.0F}) ==
          Catch::Approx(-2.0F / 3.0F).epsilon(1e-5));
}

// quadrant_8row grown to four leaves: one point per quadrant, each predicting
// the sign opposite its quadrant's mean gradient.
template <typename TreeT> void check_quadrant_signs(TreeT const &tree)
{
    CHECK(tree.params().n_leaves == 4);
    CHECK(tree.params().depth == 2);
    CHECK(predict_one(tree, std::vector<float>{0.0F, 0.0F}) > 0.0F);
    CHECK(predict_one(tree, std::vector<float>{0.0F, 2.0F}) < 0.0F);
    CHECK(predict_one(tree, std::vector<float>{2.0F, 0.0F}) > 0.0F);
    CHECK(predict_one(tree, std::vector<float>{2.0F, 2.0F}) < 0.0F);
}

// half_uniform_8row grown to three leaves at depth 2. Left leaf: grad sum
// -20, hess 4, lambda 1, so -(-20)/(4+1) = +4. Right leaves: rows {4,5}
// grad -2, hess 2, so +2/3; rows {6,7} grad +2, so -2/3.
template <typename TreeT> void check_half_uniform_leaves(TreeT const &tree)
{
    CHECK(tree.params().n_leaves == 3);
    CHECK(tree.params().depth == 2);
    CHECK(predict_one(tree, std::vector<float>{0.0F}) ==
          Catch::Approx(4.0F).epsilon(1e-5));
    CHECK(predict_one(tree, std::vector<float>{1.0F}) ==
          Catch::Approx(2.0F / 3.0F).epsilon(1e-5));
    CHECK(predict_one(tree, std::vector<float>{1.3F}) ==
          Catch::Approx(-2.0F / 3.0F).epsilon(1e-5));
}

// A tree's predictions at one point in each third of thirds_9row's feature.
template <typename TreeT> std::vector<float> thirds_curve(TreeT const &tree)
{
    std::vector<float> out;
    for (float x : {0.0F, 1.05F, 2.1F})
    {
        out.push_back(predict_one(tree, std::vector<float>{x}));
    }
    return out;
}

} // namespace bonsai::test
