#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <utility>
#include <vector>

#include "bonsai/config/errors.hpp"
#include "bonsai/config/tree_config.hpp"
#include "bonsai/grower.hpp"
#include "bonsai/types.hpp"
#include "test_grower_helpers.hpp"

using namespace bonsai;       // NOLINT
using namespace bonsai::test; // NOLINT

TEST_CASE("DepthwiseGrower: depth=1 separable yields one split, two leaves",
          "[grower][smoke]")
{
    auto const in = separable_4row();
    check_separable_halves(grow_on<DepthwiseGrower<>>(config_of_depth(1), in).tree);
}

TEST_CASE("DepthwiseGrower: depth=2 separable yields four leaves with correct routing",
          "[grower][depth]")
{
    auto const in = quadrant_8row();
    check_quadrant_signs(grow_on<DepthwiseGrower<>>(config_of_depth(2), in).tree);
}

TEST_CASE("DepthwiseGrower: max_depth=0 returns single-leaf tree", "[grower][edge]")
{
    auto const in = two_value_pair();
    TreeConfig cfg{.lambda_l2 = 1.0F, .max_depth = 0, .min_data_in_leaf = 0};
    // Sum grad = 0, sum hess = 2 → leaf value = -0/(2+1) = 0.
    check_single_leaf(grow_on<DepthwiseGrower<>>(cfg, in).tree, 0.0F);
}

TEST_CASE("DepthwiseGrower: no positive-gain split yields single leaf",
          "[grower][no_split]")
{
    auto const in = uniform_3row();
    // Root never split: depth is 0, not the loop's iteration count.
    // Sum grad = 3, sum hess = 3 → leaf value = -3/(3+1) = -0.75.
    check_single_leaf(grow_on<DepthwiseGrower<>>(config_of_depth(3), in).tree, -0.75F);
}

TEST_CASE("DepthwiseGrower: NaN predict routes via default_left", "[grower][missing]")
{
    auto const in   = separable_4row();
    auto const tree = grow_on<DepthwiseGrower<>>(config_of_depth(1), in).tree;

    // With no missing values at fit time, the splitter's default_left tie-break
    // favors `true`, so NaN inputs at predict time must route to the left leaf
    // (grad sum -2 → leaf value +2/3).
    float const nan_pred =
        predict_one(tree, std::vector<float>{std::numeric_limits<float>::quiet_NaN()});
    CHECK(std::isfinite(nan_pred));
    CHECK(nan_pred == Catch::Approx(2.0F / 3.0F).epsilon(1e-5));
}

TEST_CASE("DepthwiseGrower: min_child_hess starves all splits → single leaf",
          "[grower][min_child_hess]")
{
    // Same separable layout as the smoke test, but min_child_hess > max
    // achievable hess on either side (2.0). Every candidate is rejected;
    // root falls through to a leaf.
    auto const in          = separable_4row();
    TreeConfig starved     = config_of_depth(2);
    starved.min_child_hess = 3.0F;
    // Sum grad = 0, sum hess = 4 → leaf value = -0/(4+1) = 0.
    check_single_leaf(grow_on<DepthwiseGrower<>>(starved, in).tree, 0.0F);
}

TEST_CASE("DepthwiseGrower: asymmetric tree — one child splits, other stays a leaf",
          "[grower][asymmetric]")
{
    auto const in = half_uniform_8row();
    check_half_uniform_leaves(grow_on<DepthwiseGrower<>>(config_of_depth(2), in).tree);
}

TEST_CASE("DepthwiseGrower: empty row_indices yields zero-valued single leaf",
          "[grower][edge]")
{
    auto in = uniform_3row();
    in.rows = {};
    // Sum grad = 0, sum hess = 0 → leaf value = -0/(0+1) = 0.
    check_single_leaf(grow_on<DepthwiseGrower<>>(config_of_depth(3), in).tree, 0.0F);
}

TEST_CASE("DepthwiseGrower: unsampled rows still receive the tree's train values",
          "[grower][sampling]")
{
    // Grow on rows {0,1,3} only; row 2 (feature 0.9, right half) must still
    // get the right leaf's value in `values`, matching tree.predict.
    auto in          = separable_4row();
    in.rows          = {0, 1, 3};
    auto const grown = grow_on<DepthwiseGrower<>>(config_of_depth(2), in);

    float const oob_pred = predict_one(grown.tree, std::vector<float>{0.9F});
    CHECK(grown.values[2] == oob_pred);
    CHECK(oob_pred != 0.0F);
}

TEST_CASE("DepthwiseGrower: lambda_l1 soft-thresholds leaf values",
          "[grower][lambda_l1]")
{
    // Separable fixture: leaf grad sums are -2 and +2 with hess 2.
    // With lambda_l1 = 0.5: value = -(g -/+ 0.5) / (2 + 1) = +/- 0.5.
    auto const in   = separable_4row();
    TreeConfig cfg  = config_of_depth(1);
    cfg.lambda_l1   = 0.5F;
    auto const tree = grow_on<DepthwiseGrower<>>(cfg, in).tree;

    REQUIRE(tree.params().n_leaves == 2);
    CHECK(predict_one(tree, std::vector<float>{0.0F}) ==
          Catch::Approx(0.5F).epsilon(1e-5));
    CHECK(predict_one(tree, std::vector<float>{1.0F}) ==
          Catch::Approx(-0.5F).epsilon(1e-5));
}

TEST_CASE("DepthwiseGrower: large lambda_l1 kills all gain -> single zero leaf",
          "[grower][lambda_l1]")
{
    // |leaf grad| maxes at 2; lambda_l1 = 5 thresholds every score to zero,
    // so no split has positive gain and the root leaf value is 0.
    auto const in   = separable_4row();
    TreeConfig cfg  = config_of_depth(3);
    cfg.lambda_l1   = 5.0F;
    auto const tree = grow_on<DepthwiseGrower<>>(cfg, in).tree;

    CHECK(tree.params().n_leaves == 1);
    CHECK(predict_one(tree, std::vector<float>{0.5F}) == 0.0F);
}

TEST_CASE("DepthwiseGrower: monotone +1 forces non-decreasing predictions",
          "[grower][monotone]")
{
    auto const       in              = thirds_9row();
    TreeConfig const unconstrained   = config_of_depth(4);
    TreeConfig       constrained     = unconstrained;
    constrained.monotone_constraints = {+1};

    auto const free_curve =
        thirds_curve(grow_on<DepthwiseGrower<>>(unconstrained, in).tree);
    // Sanity: unconstrained tree is non-monotone on this data.
    CHECK((free_curve[1] < free_curve[0] || free_curve[2] < free_curve[1]));

    auto const curve = thirds_curve(grow_on<DepthwiseGrower<>>(constrained, in).tree);
    CHECK(curve[0] <= curve[1]);
    CHECK(curve[1] <= curve[2]);
}

TEST_CASE("LeafwiseGrower: monotone -1 forces non-increasing predictions",
          "[grower][monotone][leafwise]")
{
    // thirds_9row with every gradient negated: up, then down, then up.
    auto in = thirds_9row();
    for (float &g : in.grad)
    {
        g = -g;
    }
    TreeConfig cfg           = config_of_depth(4, 8);
    cfg.monotone_constraints = {-1};

    auto const curve = thirds_curve(grow_on<LeafwiseGrower<>>(cfg, in).tree);
    CHECK(curve[1] <= curve[0]);
    CHECK(curve[2] <= curve[1]);
}

TEST_CASE("Grower: an interaction group naming a feature the data lacks is refused",
          "[grower][interaction][edge]")
{
    auto       in               = separable_4row();
    TreeConfig cfg              = config_of_depth(2);
    cfg.interaction_constraints = {"0+7"};
    SECTION("depthwise")
    {
        DepthwiseGrower<> grower{cfg};
        REQUIRE_THROWS_AS(grower.grow(in.built.ds, in.grad, in.hess, in.rows),
                          ConfigError);
    }
    SECTION("leafwise")
    {
        LeafwiseGrower<> grower{cfg};
        REQUIRE_THROWS_AS(grower.grow(in.built.ds, in.grad, in.hess, in.rows),
                          ConfigError);
    }
}

TEST_CASE("Grower: an interaction group token must be a whole feature index",
          "[grower][interaction][edge]")
{
    TreeConfig cfg{.min_child_hess = 0.0F, .lambda_l2 = 1.0F, .min_data_in_leaf = 0};
    for (char const *token : {"0.9+1", "0x+1", "0+1abc", "-1", "a"})
    {
        cfg.interaction_constraints = {token};
        INFO(token);
        REQUIRE_THROWS_AS(DepthwiseGrower<>{cfg}, ConfigError);
    }
    cfg.interaction_constraints = {"0+1", "2,3", "", "+"};
    REQUIRE_NOTHROW(DepthwiseGrower<>{cfg});
}

TEST_CASE("DepthwiseGrower: interaction constraints keep groups on separate paths",
          "[grower][interaction]")
{
    // Three informative features; groups {0,1} and {2}: no root-to-leaf path
    // may use feature 2 together with 0 or 1.
    auto const in = scenario({{0.0F, 0.1F, 0.2F, 0.3F, 1.0F, 1.1F, 1.2F, 1.3F},
                              {0.0F, 1.0F, 0.1F, 1.1F, 0.2F, 1.2F, 0.3F, 1.3F},
                              {0.5F, 0.0F, 1.0F, 0.6F, 0.1F, 1.1F, 0.7F, 1.2F}},
                             {-3.0F, +1.0F, -2.0F, +2.0F, -1.0F, +3.0F, -2.5F, +1.5F});

    TreeConfig cfg              = config_of_depth(3);
    cfg.interaction_constraints = {"0,1", "2"};
    auto const tree             = grow_on<DepthwiseGrower<>>(cfg, in).tree;

    // Walk every root-to-leaf path and collect the features used.
    auto const                                               &nodes = tree.nodes();
    std::vector<std::pair<node_id_t, std::set<feature_id_t>>> stack{{0, {}}};
    while (!stack.empty())
    {
        auto [id, used] = stack.back();
        stack.pop_back();
        auto const &n = nodes[id];
        if (DenseTree::is_leaf(n))
        {
            bool const mixes_groups =
                used.contains(2) && (used.contains(0) || used.contains(1));
            CHECK(!mixes_groups);
            continue;
        }
        used.insert(n.feature_id);
        stack.push_back({n.left, used});
        stack.push_back({n.right, used});
    }
}

TEST_CASE("DepthwiseGrower: split gains are stamped on internal nodes",
          "[grower][importance]")
{
    auto const in   = separable_4row();
    auto const tree = grow_on<DepthwiseGrower<>>(config_of_depth(1), in).tree;

    auto const &gains = tree.split_gains();
    REQUIRE(gains.size() == tree.nodes().size());
    CHECK(gains[0] > 0.0F); // root split has positive gain
    for (size_t i = 0; i < tree.nodes().size(); ++i)
    {
        if (DenseTree::is_leaf(tree.nodes()[i]))
        {
            CHECK(gains[i] == 0.0F);
        }
    }
}
