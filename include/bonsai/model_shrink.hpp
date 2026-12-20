#pragma once

#include "bonsai/config/booster_config.hpp"
#include "bonsai/config/errors.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bonsai
{

inline constexpr double k_model_shrink_floor   = 0x1p-960;
inline constexpr double k_model_shrink_cut_cap = 0x1p64;

[[noreturn]] inline void refuse_model_shrink_fade()
{
    throw ConfigError("config: [booster].model_shrink_rate: the first round would "
                      "fade below 2^-960 of its fitted value; lower the rate, "
                      "learning_rate or n_iters");
}

inline void require_model_shrink_bounds(BoosterConfig const &config)
{
    double const fade =
        -std::log2(1.0 - (static_cast<double>(config.model_shrink_rate) *
                          static_cast<double>(config.learning_rate)));
    if ((static_cast<double>(config.n_iters) - 1.0) * fade >
        -std::log2(k_model_shrink_floor))
    {
        refuse_model_shrink_fade();
    }
    if (config.early_stopping_rounds > 0 &&
        (static_cast<double>(config.early_stopping_rounds) + 1.0) * fade >
            std::log2(k_model_shrink_cut_cap))
    {
        throw ConfigError("config: [booster].early_stopping_rounds: the round it keeps "
                          "would fade past 2^64 under this model_shrink_rate before "
                          "the fit stops; lower either");
    }
}

// Refuses a shrinkage setting no fit can honor: an unknown mode, a factor not
// positive, a fade out of range, or DART, which rescales earlier trees.
inline void require_model_shrink(BoosterConfig const &config)
{
    bool const decreasing = config.model_shrink_mode == "decreasing";
    if (!decreasing && config.model_shrink_mode != "constant")
    {
        throw ConfigError("config: [booster].model_shrink_mode: must be constant or "
                          "decreasing");
    }
    if (config.model_shrink_rate <= 0.0F)
    {
        return;
    }
    if (decreasing && config.model_shrink_rate >= 1.0F)
    {
        throw ConfigError("config: [booster].model_shrink_rate: must be under 1 in "
                          "decreasing mode");
    }
    if (!decreasing && static_cast<double>(config.model_shrink_rate) *
                               static_cast<double>(config.learning_rate) >=
                           1.0)
    {
        throw ConfigError("config: [booster].model_shrink_rate: times learning_rate "
                          "must be under 1 in constant mode");
    }
    if (!decreasing)
    {
        require_model_shrink_bounds(config);
    }
    if (config.dart_drop_rate > 0.0F)
    {
        throw ConfigError("config: [booster].model_shrink_rate cannot be combined "
                          "with dart_drop_rate");
    }
}

// The record a model keeps of its shrinkage. From its second round on, a
// round multiplies the model so far by factor(round) before it takes
// gradients; `kept` is the running product, so the tree of round t weighs
// kept[n - 1] / kept[t] in the model of n rounds. A tree is stored once, at
// stored_scale(round), and the model of the first n rounds is model_scale(n)
// times their stored sum: a model cut at n is the fit of n rounds, or raises
// once they fade past 2^64, further than a float leaf holds. end_fit moves
// the base so model_scale is exactly 1 at full length, which leaves a plain
// sum of trees. An empty record answers 1 everywhere.
// Broken by scaling stored leaves without moving `base` by the same number.
// Pinned by the "ModelShrink" cases in tests/unit/test_model_shrink.cpp.
class ModelShrink
{
  public:
    ModelShrink() = default;

    explicit ModelShrink(BoosterConfig const &config)
        : rate_(config.model_shrink_rate), learning_rate_(config.learning_rate),
          decreasing_(config.model_shrink_mode == "decreasing"),
          shrink_init_(config.model_shrink_init)
    {
        require_model_shrink(config);
    }

    bool empty() const
    {
        return kept_.empty();
    }

    bool shrink_init() const
    {
        return shrink_init_;
    }

    float anchor(float init) const
    {
        return shrink_init_ ? 0.0F : init;
    }

    float factor(size_t round) const
    {
        if (round == 0 || rate_ <= 0.0F)
        {
            return 1.0F;
        }
        double const rate = rate_;
        double const cut  = decreasing_ ? rate / static_cast<double>(round)
                                        : rate * static_cast<double>(learning_rate_);
        return static_cast<float>(1.0 - cut);
    }

    // Rounds a model grew before it kept a record count as unshrunk.
    float open_round(size_t round)
    {
        if (rate_ <= 0.0F && kept_.empty())
        {
            return 1.0F;
        }
        float const  now     = factor(round);
        double const before  = kept_.empty() || round == 0
                                   ? 1.0
                                   : kept_[std::min(round, kept_.size()) - 1];
        double const product = before * static_cast<double>(now);
        if (product < k_model_shrink_floor)
        {
            refuse_model_shrink_fade();
        }
        kept_.resize(round, before);
        kept_.push_back(product);
        return now;
    }

    double stored_scale(size_t round) const
    {
        assert(round < kept_.size());
        return base_ / kept_[round];
    }

    double model_scale(size_t n_rounds) const
    {
        if (kept_.empty())
        {
            return 1.0;
        }
        assert(n_rounds <= kept_.size());
        double const scale = (n_rounds == 0 ? 1.0 : kept_[n_rounds - 1]) / base_;
        if (scale > k_model_shrink_cut_cap)
        {
            throw std::invalid_argument(std::format(
                "model shrinkage: a cut at round {} reads rounds that have faded past "
                "2^64 against the model's last round, further than a stored leaf holds",
                n_rounds));
        }
        return scale;
    }

    // Holds stored_scale(round) under 2^32 by dropping the base in powers of
    // two, which round nothing; returns what the stored model takes first.
    double scale_base(size_t round)
    {
        double scale = 1.0;
        while (stored_scale(round) > k_stored_scale_cap)
        {
            base_ /= k_stored_scale_cap;
            scale /= k_stored_scale_cap;
        }
        return scale;
    }

    // Returns what the stored model takes for model_scale(n_rounds) to be 1.
    double end_fit(size_t n_rounds)
    {
        if (kept_.empty() || n_rounds == 0)
        {
            return 1.0;
        }
        double const scale = model_scale(n_rounds);
        base_              = kept_[n_rounds - 1];
        return scale;
    }

    void truncate(size_t n_rounds)
    {
        if (n_rounds < kept_.size())
        {
            kept_.resize(n_rounds);
        }
    }

    std::vector<double> const &kept() const
    {
        return kept_;
    }

    double base() const
    {
        return base_;
    }

    void load(std::vector<double> kept, double base)
    {
        kept_ = std::move(kept);
        base_ = base;
    }

  private:
    static constexpr double k_stored_scale_cap = 0x1p32;

    float               rate_          = 0.0F;
    float               learning_rate_ = 0.0F;
    bool                decreasing_    = false;
    bool                shrink_init_   = false;
    std::vector<double> kept_;
    double              base_ = 1.0;
};

} // namespace bonsai
