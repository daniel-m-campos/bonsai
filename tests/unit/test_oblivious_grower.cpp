#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "bonsai/config/errors.hpp"
#include "bonsai/config/tree_config.hpp"
#include "bonsai/grower.hpp"
#include "bonsai/types.hpp"
#include "test_grower_helpers.hpp"

using namespace bonsai;       // NOLINT
using namespace bonsai::test; // NOLINT

TEST_CASE("ObliviousGrower: depth=1 separable yields one split, two leaves",
          "[grower][oblivious][smoke]")
{
    auto const in = separable_4row();
    check_separable_halves(grow_on<ObliviousGrower<>>(config_of_depth(1), in).tree);
}

TEST_CASE("ObliviousGrower: depth=2 separable yields four leaves with correct routing",
          "[grower][oblivious][depth]")
{
    auto const in = quadrant_8row();
    check_quadrant_signs(grow_on<ObliviousGrower<>>(config_of_depth(2), in).tree);
}

TEST_CASE("ObliviousGrower: max_depth=0 returns single-leaf tree",
          "[grower][oblivious][edge]")
{
    auto const in = two_value_pair();
    TreeConfig cfg{.lambda_l2 = 1.0F, .max_depth = 0, .min_data_in_leaf = 0};
    // Sum grad = 0, sum hess = 2 → leaf value = -0/(2+1) = 0.
    check_single_leaf(grow_on<ObliviousGrower<>>(cfg, in).tree, 0.0F);
}

TEST_CASE("ObliviousGrower: no positive-gain split yields single leaf",
          "[grower][oblivious][no_split]")
{
    auto const in = uniform_3row();
    // Sum grad = 3, sum hess = 3 → leaf value = -3/(3+1) = -0.75.
    check_single_leaf(grow_on<ObliviousGrower<>>(config_of_depth(3), in).tree, -0.75F);
}

TEST_CASE("ObliviousGrower: NaN predict routes via default_left",
          "[grower][oblivious][missing]")
{
    auto const in   = separable_4row();
    auto const tree = grow_on<ObliviousGrower<>>(config_of_depth(1), in).tree;

    float const nan_pred =
        predict_one(tree, std::vector<float>{std::numeric_limits<float>::quiet_NaN()});
    CHECK(std::isfinite(nan_pred));
    CHECK(nan_pred == Catch::Approx(2.0F / 3.0F).epsilon(1e-5));
}

TEST_CASE("ObliviousGrower: min_child_hess starves all splits → single leaf",
          "[grower][oblivious][min_child_hess]")
{
    auto const in          = separable_4row();
    TreeConfig starved     = config_of_depth(2);
    starved.min_child_hess = 3.0F;
    // Sum grad = 0, sum hess = 4 → leaf value = -0/(4+1) = 0.
    check_single_leaf(grow_on<ObliviousGrower<>>(starved, in).tree, 0.0F);
}

TEST_CASE("ObliviousGrower: empty row_indices yields zero-valued single leaf",
          "[grower][oblivious][edge]")
{
    auto in = uniform_3row();
    in.rows = {};
    check_single_leaf(grow_on<ObliviousGrower<>>(config_of_depth(3), in).tree, 0.0F);
}

TEST_CASE("ObliviousGrower: level with no gain stops growth before max_depth",
          "[grower][oblivious][early_stop]")
{
    // separable_4row: grad {-1,-1,+1,+1}. The level-1 split separates the two
    // halves; within each child, grads are uniform so no further split has
    // positive gain. With max_depth=3, an oblivious grower must stop at
    // depth=1 (all-or-nothing) — n_leaves stays at 2, not 4 or 8.
    auto const in   = separable_4row();
    auto const tree = grow_on<ObliviousGrower<>>(config_of_depth(3), in).tree;

    CHECK(tree.params().depth == 1);
    CHECK(tree.params().n_leaves == 2);
}

// INVARIANT: levelwise-rejects-interaction-constraints
// The levelwise (oblivious) grower rejects interaction constraints at
// construction rather than silently ignoring them, on both the CPU and CUDA
// engines: the throw is in the shared template, so an engine cannot opt out
// of it. Monotone constraints are honoured rather than rejected, by
// project_monotone; interaction constraints have no equivalent projection,
// because they constrain which features may share a path rather than how
// leaf values are ordered.
TEST_CASE("ObliviousGrower: rejects constraints it cannot honour at construction",
          "[grower][oblivious][ctor][invariant]")
{
    SECTION("a monotone direction is accepted")
    {
        TreeConfig cfg{};
        cfg.monotone_constraints = {0, 1, 0};
        CHECK_NOTHROW(ObliviousGrower<>{cfg});
    }
    SECTION("an all-zero monotone list is not a constraint")
    {
        TreeConfig cfg{};
        cfg.monotone_constraints = {0, 0, 0};
        CHECK_NOTHROW(ObliviousGrower<>{cfg});
    }
    SECTION("an interaction group throws")
    {
        TreeConfig cfg{};
        cfg.interaction_constraints = {"0,1"};
        CHECK_THROWS_AS(ObliviousGrower<>{cfg}, ConfigError);
    }
}

// INVARIANT: levelwise-monotone-holds
// A levelwise fit under a monotone constraint produces predictions ordered by
// that feature, on both the CPU and CUDA engines. The mechanism is a
// projection of the leaf table onto the monotone cone (project_monotone), not
// a veto during growth: the finished table is projected, and each level is
// chosen on the score its own projected table would have, so a cut whose gain
// the projection takes back is not made.
TEST_CASE("ObliviousGrower: monotone +1 forces non-decreasing predictions",
          "[grower][oblivious][monotone][invariant]")
{
    auto const       in              = thirds_9row();
    TreeConfig const unconstrained   = config_of_depth(3);
    TreeConfig       constrained     = unconstrained;
    constrained.monotone_constraints = {+1};

    auto const free_tree  = grow_on<ObliviousGrower<>>(unconstrained, in).tree;
    auto const free_curve = thirds_curve(free_tree);
    CHECK((free_curve[1] < free_curve[0] || free_curve[2] < free_curve[1]));

    auto const mono_tree = grow_on<ObliviousGrower<>>(constrained, in).tree;
    auto const curve     = thirds_curve(mono_tree);
    CHECK(curve[0] <= curve[1]);
    CHECK(curve[1] <= curve[2]);

    SECTION("a level the projection would undo is not grown")
    {
        // The first cut, between the second third and the last, rises and
        // both searches make it. The unconstrained second cut separates the
        // first third (value +0.75) from the second (-1.5), which a +1
        // constraint pools straight back; no other cut gains under the
        // projection either, so the constrained tree stops at one level.
        REQUIRE(free_tree.splits().size() >= 2);
        REQUIRE(mono_tree.splits().size() == 1);
        CHECK(mono_tree.splits()[0].threshold == free_tree.splits()[0].threshold);
    }
}

TEST_CASE("ObliviousGrower: monotone -1 forces non-increasing predictions",
          "[grower][oblivious][monotone]")
{
    auto const in            = thirds_9row();
    TreeConfig cfg           = config_of_depth(3);
    cfg.monotone_constraints = {-1};

    auto const curve = thirds_curve(grow_on<ObliviousGrower<>>(cfg, in).tree);
    CHECK(curve[1] <= curve[0]);
    CHECK(curve[2] <= curve[1]);
}
