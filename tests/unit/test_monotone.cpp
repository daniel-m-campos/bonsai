#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "bonsai/monotone.hpp"
#include "bonsai/split.hpp"

using namespace bonsai; // NOLINT

namespace
{

std::vector<float> projected(std::vector<int> const   &levels,
                             std::vector<float> const &weights,
                             std::vector<float>        table)
{
    project_monotone(std::span<int const>{levels}, std::span<float const>{weights},
                     std::span<float>{table});
    return table;
}

std::vector<uint32_t> chain_order(std::vector<int> const &levels)
{
    return monotone_chains(std::span<int const>{levels}).order;
}

struct LeafDraw
{
    std::vector<ScoreLeaf> leaves;
    std::vector<float>     values;
    std::vector<float>     weights;
};

LeafDraw random_leaves(std::mt19937 &rng, size_t n)
{
    std::normal_distribution<double>       grad{0.0, 3.0};
    std::uniform_real_distribution<double> hess{0.0, 5.0};
    LeafDraw                               draw;
    for (size_t leaf = 0; leaf < n; ++leaf)
    {
        ScoreLeaf const one = score_leaf(grad(rng), rng() % 5 == 0 ? 0.0 : hess(rng),
                                         0.0, rng() % 4 == 0 ? 0.0 : 1.0);
        draw.leaves.push_back(one);
        draw.values.push_back(
            one.weight > 0.0 ? static_cast<float>(-one.grad / one.weight) : 0.0F);
        draw.weights.push_back(static_cast<float>(one.weight));
    }
    return draw;
}

// A leaf of no weight (no hessian under lambda_l2 = 0) scores nothing, as
// `score` has it, whatever value the projection hands it.
double table_objective(LeafDraw const &draw)
{
    double total = 0.0;
    for (size_t leaf = 0; leaf < draw.leaves.size(); ++leaf)
    {
        if (draw.leaves[leaf].weight <= 0.0)
        {
            continue;
        }
        double const x = draw.values[leaf];
        total -=
            (2.0 * draw.leaves[leaf].grad * x) + (draw.leaves[leaf].weight * x * x);
    }
    return total;
}

double pooled_objective(LeafChains const &chains, std::span<ScoreLeaf const> leaves)
{
    std::vector<ScoreLeaf> stack(chains.chain_len);
    double                 total = 0.0;
    uint32_t               top   = 0;
    for (size_t k = 0; k < chains.order.size(); ++k)
    {
        top = pool_leaf(stack.data(), top, leaves[chains.order[k]]);
        if ((k + 1) % chains.chain_len == 0)
        {
            total += pool_score(stack.data(), top);
            top = 0;
        }
    }
    return total;
}

} // namespace

TEST_CASE("MonotoneProjection: an unconstrained table is left alone",
          "[monotone][edge]")
{
    std::vector<float> const table{5.0F, 1.0F, 9.0F, 2.0F};
    CHECK(projected({0, 0}, {1.0F, 1.0F, 1.0F, 1.0F}, table) == table);
}

TEST_CASE("MonotoneProjection: an already-ordered table is left alone", "[monotone]")
{
    std::vector<float> const table{1.0F, 2.0F, 3.0F, 4.0F};
    CHECK(projected({+1, +1}, {1.0F, 1.0F, 1.0F, 1.0F}, table) == table);
}

TEST_CASE("MonotoneProjection: an increasing level averages an inverted pair",
          "[monotone]")
{
    // Leaf 0 is the left child (feature below the cut), leaf 1 the right. A +1
    // constraint requires leaf 0 <= leaf 1, so the inverted pair merges at the
    // weighted mean and both leaves take it.
    auto const out = projected({+1}, {1.0F, 1.0F}, {5.0F, 1.0F});
    CHECK(out[0] == Catch::Approx(3.0F));
    CHECK(out[1] == Catch::Approx(3.0F));
}

TEST_CASE("MonotoneProjection: a decreasing level orders the pair the other way",
          "[monotone]")
{
    CHECK(projected({-1}, {1.0F, 1.0F}, {5.0F, 1.0F}) ==
          std::vector<float>{5.0F, 1.0F});

    auto const out = projected({-1}, {1.0F, 1.0F}, {1.0F, 5.0F});
    CHECK(out[0] == Catch::Approx(3.0F));
    CHECK(out[1] == Catch::Approx(3.0F));
}

TEST_CASE("MonotoneProjection: weights pull the merged value toward the heavier leaf",
          "[monotone]")
{
    // Same inverted pair as above, but leaf 1 carries three times the hessian:
    // the merged value is (1*4 + 3*0) / 4 = 1, not the unweighted 2.
    auto const out = projected({+1}, {1.0F, 3.0F}, {4.0F, 0.0F});
    CHECK(out[0] == Catch::Approx(1.0F));
    CHECK(out[1] == Catch::Approx(1.0F));
}

TEST_CASE("MonotoneProjection: a free level splits the leaves into independent groups",
          "[monotone]")
{
    // Level 0 free, level 1 constrained +1. Level 0 is the high bit, so leaves
    // {0,1} form one group and {2,3} another; an inversion in one must not move
    // the other.
    auto const out =
        projected({0, +1}, {1.0F, 1.0F, 1.0F, 1.0F}, {5.0F, 1.0F, 10.0F, 20.0F});
    CHECK(out[0] == Catch::Approx(3.0F));
    CHECK(out[1] == Catch::Approx(3.0F));
    CHECK(out[2] == Catch::Approx(10.0F));
    CHECK(out[3] == Catch::Approx(20.0F));
}

TEST_CASE("MonotoneProjection: two constrained levels satisfy the product order",
          "[monotone]")
{
    // Both levels +1. Leaf index bits are (level0, level1), so leaf 0 is the
    // lattice bottom and leaf 3 the top, with 1 and 2 incomparable to each
    // other. A fully inverted table must come out non-decreasing along every
    // covering pair.
    auto const out =
        projected({+1, +1}, {1.0F, 1.0F, 1.0F, 1.0F}, {4.0F, 3.0F, 2.0F, 1.0F});
    CHECK(out[0] <= out[1]);
    CHECK(out[0] <= out[2]);
    CHECK(out[1] <= out[3]);
    CHECK(out[2] <= out[3]);
}

TEST_CASE("MonotoneProjection: mixed directions order each level by its own sign",
          "[monotone]")
{
    // Level 0 increasing, level 1 decreasing. Within a fixed level-0 bit the
    // right child must not exceed the left; across level 0 the low half must
    // not exceed the high half at the same level-1 outcome.
    auto const out =
        projected({+1, -1}, {1.0F, 1.0F, 1.0F, 1.0F}, {1.0F, 2.0F, 3.0F, 4.0F});
    CHECK(out[0] >= out[1]);
    CHECK(out[2] >= out[3]);
    CHECK(out[0] <= out[2]);
    CHECK(out[1] <= out[3]);
}

TEST_CASE("MonotoneProjection: a zero-weight block falls back to the plain mean",
          "[monotone][edge]")
{
    // Empty leaves carry zero hessian and a zero value. A merged block of only
    // those has no weighted mean to take, and dividing by its total weight
    // would be a division by zero rather than a number.
    auto const out = projected({+1}, {0.0F, 0.0F}, {5.0F, 1.0F});
    CHECK(out[0] == Catch::Approx(3.0F));
    CHECK(out[1] == Catch::Approx(3.0F));
}

TEST_CASE("MonotoneProjection: a longer chain merges only what it must", "[monotone]")
{
    // One constrained level over three levels of tree: leaves 0..7 with level 2
    // constrained means four independent adjacent pairs.
    auto const out = projected({0, 0, +1}, std::vector<float>(8, 1.0F),
                               {2.0F, 1.0F, 0.0F, 5.0F, 9.0F, 9.0F, 4.0F, 3.0F});
    CHECK(out[0] == Catch::Approx(1.5F));
    CHECK(out[1] == Catch::Approx(1.5F));
    CHECK(out[2] == Catch::Approx(0.0F));
    CHECK(out[3] == Catch::Approx(5.0F));
    CHECK(out[4] == Catch::Approx(9.0F));
    CHECK(out[5] == Catch::Approx(9.0F));
    CHECK(out[6] == Catch::Approx(3.5F));
    CHECK(out[7] == Catch::Approx(3.5F));
}

TEST_CASE("MonotoneChains: a tree with no constrained level chains no leaves",
          "[monotone][edge]")
{
    LeafChains const chains = monotone_chains(std::vector<int>{0, 0});
    CHECK(chains.chain_len == 1);
    CHECK(chains.order == std::vector<uint32_t>{0, 2, 1, 3});
    CHECK(monotone_chains({}).order == std::vector<uint32_t>{0});
}

TEST_CASE("MonotoneChains: a level's sign says which child ranks first", "[monotone]")
{
    CHECK(chain_order({+1}) == std::vector<uint32_t>{0, 1});
    CHECK(chain_order({-1}) == std::vector<uint32_t>{1, 0});
    CHECK(chain_order({+1, -1}) == std::vector<uint32_t>{1, 0, 3, 2});
}

TEST_CASE("MonotoneChains: free levels cut the leaves into runs of one chain each",
          "[monotone]")
{
    LeafChains const late = monotone_chains(std::vector<int>{0, +1});
    CHECK(late.chain_len == 2);
    CHECK(late.order == std::vector<uint32_t>{0, 1, 2, 3});

    LeafChains const early = monotone_chains(std::vector<int>{+1, 0});
    CHECK(early.chain_len == 2);
    CHECK(early.order == std::vector<uint32_t>{0, 2, 1, 3});
}

TEST_CASE("MonotoneChains: projected scoring stops at six constrained levels",
          "[monotone][edge]")
{
    CHECK(scores_chains(std::vector<int>{}));
    CHECK(scores_chains(std::vector<int>{+1, -1, +1, 0, 0, +1, -1}));
    CHECK_FALSE(scores_chains(std::vector<int>{+1, -1, +1, 0, +1, +1, -1}));
}

// INVARIANT: pooled-chain-scores-the-projected-table
// The level finder never builds a candidate's projected leaf table. It pools
// each chain one leaf at a time and scores the blocks, and that number is the
// regularised objective of the table project_monotone would produce from the
// same leaves under hessian plus lambda_l2 weights. So the gain a level is
// chosen on is the gain its finished, projected table delivers.
TEST_CASE("MonotoneChains: pooling a chain scores the projected table",
          "[monotone][invariant]")
{
    std::mt19937 rng(1219);
    for (int trial = 0; trial < 400; ++trial)
    {
        std::vector<int> levels(1 + (rng() % 5));
        for (int &direction : levels)
        {
            direction = static_cast<int>(rng() % 3) - 1;
        }
        LeafDraw draw = random_leaves(rng, size_t{1} << levels.size());
        project_monotone(levels, draw.weights, draw.values);

        double const want = table_objective(draw);
        double const got  = pooled_objective(monotone_chains(levels), draw.leaves);
        REQUIRE(got == Catch::Approx(want).epsilon(1e-6).margin(1e-6));
    }
}

TEST_CASE("MonotoneChains: a leaf nothing pools with scores as an unconstrained one",
          "[monotone]")
{
    ScoreLeaf       stack[2];
    ScoreLeaf const low  = score_leaf(+2.0, 3.0, 0.5, 1.0);
    ScoreLeaf const high = score_leaf(-4.0, 1.0, 0.5, 1.0);
    uint32_t        top  = pool_leaf(stack, 0, low);
    top                  = pool_leaf(stack, top, high);
    REQUIRE(top == 2);
    CHECK(pool_score(stack, top) ==
          score(+2.0, 3.0, 0.5, 1.0) + score(-4.0, 1.0, 0.5, 1.0));
}
