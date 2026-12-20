#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <numeric>
#include <vector>

#include "bonsai/config/tree_config.hpp"
#include "bonsai/detail/column_batch.hpp"
#include "bonsai/grower.hpp"
#include "bonsai/histogram.hpp"
#include "bonsai/types.hpp"
#include "test_grower_helpers.hpp"

using namespace bonsai;       // NOLINT
using namespace bonsai::test; // NOLINT

TEST_CASE("LeafwiseGrower: separable yields one split, two leaves",
          "[grower][leafwise][smoke]")
{
    auto const in = separable_4row();
    check_separable_halves(grow_on<LeafwiseGrower<>>(config_of_depth(1, 31), in).tree);
}

TEST_CASE("LeafwiseGrower: max_leaves=1 returns single root leaf",
          "[grower][leafwise][edge]")
{
    auto const in = separable_4row();
    // Sum grad = 0, sum hess = 4 → leaf value = 0.
    check_single_leaf(grow_on<LeafwiseGrower<>>(config_of_depth(6, 1), in).tree, 0.0F);
}

TEST_CASE("LeafwiseGrower: max_depth=0 returns single-leaf tree",
          "[grower][leafwise][edge]")
{
    auto const in = two_value_pair();
    TreeConfig cfg{
        .lambda_l2 = 1.0F, .max_depth = 0, .min_data_in_leaf = 0, .max_leaves = 31};
    check_single_leaf(grow_on<LeafwiseGrower<>>(cfg, in).tree, 0.0F);
}

TEST_CASE("LeafwiseGrower: no positive-gain split yields single leaf",
          "[grower][leafwise][no_split]")
{
    auto const in = uniform_3row();
    // Sum grad = 3, sum hess = 3 → leaf value = -3/(3+1) = -0.75.
    check_single_leaf(grow_on<LeafwiseGrower<>>(config_of_depth(3, 31), in).tree,
                      -0.75F);
}

TEST_CASE("LeafwiseGrower: leaf budget stops growth at exactly max_leaves",
          "[grower][leafwise][budget]")
{
    auto const in   = quadrant_8row();
    auto const tree = grow_on<LeafwiseGrower<>>(config_of_depth(6, 3), in).tree;

    CHECK(tree.params().n_leaves == 3);
    CHECK(tree.params().depth == 2);

    // Root splits on f1; both children have equal-gain f0 splits, so the
    // tie-break (lower node id) expands the left (f1-lo) child. Its leaves:
    //   rows {0,1}: grad -1, hess 2 → +1/3;  rows {4,5}: grad -10 → +10/3.
    // The f1-hi child stays a leaf: grad +11, hess 4 → -11/5.
    float const p_lolo = predict_one(tree, std::vector<float>{0.0F, 0.0F});
    float const p_hilo = predict_one(tree, std::vector<float>{2.0F, 0.0F});
    float const p_lohi = predict_one(tree, std::vector<float>{0.0F, 2.0F});
    float const p_hihi = predict_one(tree, std::vector<float>{2.0F, 2.0F});
    CHECK(p_lolo == Catch::Approx(1.0F / 3.0F).epsilon(1e-5));
    CHECK(p_hilo == Catch::Approx(10.0F / 3.0F).epsilon(1e-5));
    CHECK(p_lohi == Catch::Approx(-11.0F / 5.0F).epsilon(1e-5));
    CHECK(p_hihi == Catch::Approx(-11.0F / 5.0F).epsilon(1e-5));
}

TEST_CASE("LeafwiseGrower: max_leaves=0 is unbounded (depth-capped only)",
          "[grower][leafwise][budget]")
{
    auto const       in   = quadrant_8row();
    TreeConfig const cfg  = config_of_depth(2, 0);
    auto const       tree = grow_on<LeafwiseGrower<>>(cfg, in).tree;

    // Fully grown to the depth cap: same 4 leaves as depthwise at depth 2.
    CHECK(tree.params().n_leaves == 4);
    CHECK(tree.params().depth == 2);

    auto const dw_tree = grow_on<DepthwiseGrower<>>(cfg, in).tree;
    for (auto const &pt :
         {std::vector<float>{0.0F, 0.0F}, {0.0F, 2.0F}, {2.0F, 0.0F}, {2.0F, 2.0F}})
    {
        CHECK(predict_one(tree, pt) == predict_one(dw_tree, pt));
    }
}

TEST_CASE("LeafwiseGrower: max_depth caps growth below the leaf budget",
          "[grower][leafwise][depth]")
{
    auto const in   = quadrant_8row();
    auto const tree = grow_on<LeafwiseGrower<>>(config_of_depth(1, 100), in).tree;

    CHECK(tree.params().n_leaves == 2);
    CHECK(tree.params().depth == 1);
}

TEST_CASE("LeafwiseGrower: grows unbalanced tree when one side has no gain",
          "[grower][leafwise][asymmetric]")
{
    auto const in = half_uniform_8row();
    check_half_uniform_leaves(
        grow_on<LeafwiseGrower<>>(config_of_depth(3, 0), in).tree);
}

TEST_CASE("LeafwiseGrower: identical inputs grow identical trees",
          "[grower][leafwise][determinism]")
{
    auto const       in = quadrant_8row();
    LeafwiseGrower<> grower{config_of_depth(4, 3)};
    auto [tree_a, values_a, tree_a_lids, tree_a_bounds] =
        grower.grow(in.built.ds, in.grad, in.hess, in.rows);
    auto [tree_b, values_b, tree_b_lids, tree_b_bounds] =
        grower.grow(in.built.ds, in.grad, in.hess, in.rows);

    REQUIRE(tree_a.nodes().size() == tree_b.nodes().size());
    for (size_t i = 0; i < tree_a.nodes().size(); ++i)
    {
        auto const &a = tree_a.nodes()[i];
        auto const &b = tree_b.nodes()[i];
        CHECK(a.feature_id == b.feature_id);
        CHECK(a.threshold_or_value == b.threshold_or_value);
        CHECK(a.left == b.left);
        CHECK(a.right == b.right);
        CHECK(a.default_left == b.default_left);
    }
    CHECK(values_a == values_b);
}

TEST_CASE("LeafwiseGrower: empty row_indices yields zero-valued single leaf",
          "[grower][leafwise][edge]")
{
    auto in = uniform_3row();
    in.rows = {};
    check_single_leaf(grow_on<LeafwiseGrower<>>(config_of_depth(3, 31), in).tree, 0.0F);
}

namespace
{

ScenarioInputs regression(size_t rows, size_t features)
{
    auto const     batch = random_batch(rows, features, 19);
    size_t const   n     = batch.labels.size();
    ScenarioInputs in{.built = build(batch),
                      .grad  = std::vector<float>(n),
                      .hess  = std::vector<float>(n, 1.0F),
                      .rows  = iota_rows(n)};
    // The label is a feature-weighted sum whose mean grows with the feature
    // count, so the gradient is centered and scaled the way a base score
    // would, or a wide draw's split gains cancel in float.
    float const mean = std::accumulate(batch.labels.begin(), batch.labels.end(), 0.0F) /
                       static_cast<float>(n);
    for (size_t r = 0; r < n; ++r)
    {
        in.grad[r] = -(batch.labels[r] - mean) / static_cast<float>(features);
    }
    return in;
}

std::vector<float> row_of(detail::ColumnBatch const &batch, size_t r)
{
    std::vector<float> x(batch.features.size());
    for (size_t j = 0; j < x.size(); ++j)
    {
        x[j] = batch.features[j][r];
    }
    return x;
}

} // namespace

TEST_CASE("LeafwiseGrower: a leaf budget that cannot bind grows the depthwise tree",
          "[grower][leafwise][fit]")
{
    // INVARIANT: leaf-budget-cannot-bind-is-depthwise
    // A depth-D tree has at most 2^D leaves, so a budget of 0 or of 2^D and
    // above never stops an expansion: every leaf with positive gain splits,
    // the same set depthwise splits. Sibling histograms are paired by
    // subtraction in both growers, so leaf values agree to float rounding.
    size_t const features_at_threshold = 1024;
    auto         in                    = regression(1024, features_at_threshold);

    TreeConfig cfg = config_of_depth(5, 32);
    SECTION("plain") {}
    SECTION("unbounded budget")
    {
        cfg.max_leaves = 0;
    }
    SECTION("min_data_in_leaf prunes the same leaves")
    {
        cfg.min_data_in_leaf = 60;
    }
    SECTION("monotone bounds propagate the same way")
    {
        cfg.monotone_constraints = {+1, -1, 0, +1};
    }
    SECTION("interaction groups gate the same paths")
    {
        cfg.interaction_constraints = {"0,1,2", "3,4", "5"};
    }
    SECTION("the per-tree feature draw is shared")
    {
        cfg.feature_fraction = 0.5F;
    }

    auto const d_tree = grow_on<DepthwiseGrower<>>(cfg, in).tree;
    auto const l_tree = grow_on<LeafwiseGrower<>>(cfg, in).tree;

    REQUIRE(d_tree.params().n_leaves > 4);
    CHECK(l_tree.params().n_leaves == d_tree.params().n_leaves);
    CHECK(l_tree.params().depth == d_tree.params().depth);
    for (size_t r = 0; r < in.rows.size(); r += 97)
    {
        auto const x = row_of(in.built.batch, r);
        CHECK(predict_one(l_tree, x) ==
              Catch::Approx(predict_one(d_tree, x)).margin(1e-5));
    }
}

TEST_CASE("LeafwiseGrower: a small node arena hands a budget that cannot bind to the "
          "level plane",
          "[grower][leafwise][fit]")
{
    // INVARIANT: leaf-plane-hands-small-arenas-to-the-level-plane
    // The plane is picked per fit from the node arena's size: below
    // k_level_plane_arena_bytes the level plane's eight rounds beat the leaf
    // plane's one round per leaf, above it the leaf plane's cache-resident
    // fill wins. A binding budget never hands over.
    auto const narrow = regression(64, 6);
    auto const wide   = regression(64, 1024);
    CHECK(LeafwiseGrower<>::node_arena_bytes(narrow.built.ds) ==
          6 * k_feature_stride * sizeof(HistCell));
    CHECK(LeafwiseGrower<>::node_arena_bytes(wide.built.ds) ==
          1024 * k_feature_stride * sizeof(HistCell));
    CHECK(LeafwiseGrower<>::on_level_plane(narrow.built.ds));
    CHECK_FALSE(LeafwiseGrower<>::on_level_plane(wide.built.ds));

    TreeConfig cfg{.max_depth = 5, .max_leaves = 32};
    CHECK_FALSE(cfg.leaves_bounded());
    cfg.max_leaves = 31;
    CHECK(cfg.leaves_bounded());
    cfg.max_leaves = 0;
    CHECK_FALSE(cfg.leaves_bounded());
    cfg.max_depth  = 40;
    cfg.max_leaves = 1U << 31U;
    CHECK(cfg.leaves_bounded());
}

TEST_CASE("LeafwiseGrower: a budget one under 2^depth binds",
          "[grower][leafwise][edge]")
{
    auto const       in     = regression(4096, 6);
    TreeConfig const cfg    = config_of_depth(4, 15);
    auto const       d_tree = grow_on<DepthwiseGrower<>>(cfg, in).tree;
    auto const       l_tree = grow_on<LeafwiseGrower<>>(cfg, in).tree;
    REQUIRE(d_tree.params().n_leaves == 16);
    CHECK(l_tree.params().n_leaves == 15);
}
