#pragma once

#include <cstdint>
#include <string>

namespace bonsai
{

struct BoosterConfig
{
    uint32_t n_iters       = 100;
    float    learning_rate = 0.05F;
    uint32_t random_seed   = 42;
    // 0 = silent; else the fit logs this many progress ticks.
    uint32_t log_intervals = 0;
    // 0 = off; else stop when the first valid set's objective hasn't improved
    // for this many iterations.
    uint32_t early_stopping_rounds = 0;
    // DART: probability of dropping each existing tree per iteration.
    // 0 = plain gradient boosting. Incompatible with early stopping
    // (invariants: dart-excludes-early-stopping).
    float dart_drop_rate = 0.0F;
    // Model shrinkage (ModelShrink); 0 = off. model_shrink_init also shrinks
    // the initial score, as CatBoost does; the default shrinks the trees
    // toward it (invariants: shrunk-init-loses-an-uncentered-target).
    float       model_shrink_rate = 0.0F;
    std::string model_shrink_mode = "constant";
    bool        model_shrink_init = false;

    bool operator==(BoosterConfig const &) const = default;
};

} // namespace bonsai
