#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "bonsai/tree.hpp"

namespace bonsai
{

// The order monotone constraints put on an oblivious tree's leaves; the final
// projection, the level finder and the device finder all walk it. For 2^D
// leaves indexed by level outcomes (level 0 the most significant bit, 0 the
// left child) `order` lists every leaf once in runs of `chain_len`. A run is
// one chain: the leaves that agree on every free level, ranked so a table is
// monotone exactly when it is nondecreasing along each run. A -1 level ranks
// its right child first. With no constrained level every leaf is its own
// chain. Pinned by the "MonotoneChains" cases in tests/unit/test_monotone.cpp.
struct LeafChains
{
    std::vector<uint32_t> order;
    size_t                chain_len = 1;

    size_t size() const
    {
        return order.size() / chain_len;
    }

    std::span<uint32_t const> operator[](size_t c) const
    {
        return std::span(order).subspan(c * chain_len, chain_len);
    }
};

LeafChains monotone_chains(std::span<int const> level_directions);

// How many constrained levels a tree may hold while its next level is still
// scored on pooled chains. Six keeps a cut's chain at 64 leaves, which a
// device thread holds on its own stack; deeper, a level is scored unpooled
// again and the final projection alone enforces the constraint.
inline constexpr size_t k_scored_monotone_levels = 6;
inline constexpr size_t k_scored_chain_leaves = size_t{1} << k_scored_monotone_levels;

inline bool scores_chains(std::span<int const> level_directions)
{
    return static_cast<size_t>(std::ranges::count_if(level_directions, [](int direction)
                                                     { return direction != 0; })) <
           k_scored_monotone_levels;
}

// Projects an oblivious tree's finished leaf values onto the nearest table
// that honors every monotone constraint. There is no split veto: the level
// finder scores each cut on this same projection
// (HistogramLevelSplitFinder), and this makes the finished table monotone.
//
// What it guarantees. `leaf_table` holds 2^D leaves indexed by the bit vector
// of level outcomes, level 0 the most significant bit and 0 meaning the left
// (below-threshold) child (INVARIANT perfect-tree-numbering-one-scheme).
// `level_directions[lvl]` is +1, -1 or 0 for the feature that level cut. On
// return every pair of leaves differing only in a constrained level's bit is
// ordered by that level's sign. Because monotone functions are closed under
// addition and positive scaling and boosting is a positively weighted sum of
// trees, a per-tree projection makes the whole ensemble monotone exactly,
// which is why the end-to-end violation is 0 and not merely small.
//
// What breaks it. Anything that rewrites leaf values after the projection
// runs: leaf renewal (MAE, Huber, Quantile) does exactly that, so the booster
// projects again once renewal has finished. `weights` must be parallel to
// `leaf_table`; pass each leaf's hessian sum plus lambda_l2 during growth,
// since isotonic regression on the Newton step under those weights is the
// constrained minimizer of the regularized second-order objective, and the
// row counts after renewal, where the leaf values are no longer Newton steps.
//
// What it is not. With two or more constrained levels the leaves form a
// partial order rather than a chain, and this runs isotonic regression along
// one linear extension of it. Every constraint is satisfied, but the result
// need not be the L2-nearest monotone table; a single constrained level is
// exact. CatBoost's SymmetricTree path accepts the same approximation.
//
// Pinned by tests/unit/test_monotone.cpp, and end to end by INVARIANT
// levelwise-monotone-holds.
void project_monotone(std::span<int const>   level_directions,
                      std::span<float const> weights, std::span<float> leaf_table);

inline std::vector<int>
monotone_levels(std::span<ObliviousTree::LevelSplit const> splits,
                std::span<int const>                       constraints)
{
    std::vector<int> directions;
    directions.reserve(splits.size());
    for (auto const &split : splits)
    {
        directions.push_back(
            split.feature_id < constraints.size() ? constraints[split.feature_id] : 0);
    }
    return directions;
}

inline bool has_monotone_constraint(std::span<int const> constraints)
{
    return std::ranges::any_of(constraints,
                               [](int direction) { return direction != 0; });
}

} // namespace bonsai
