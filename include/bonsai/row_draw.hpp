#pragma once

#include <cstddef>
#include <cstdint>
#include <variant>

namespace bonsai
{

// Philox2x32-10 (Salmon et al., SC11): a keyed bijection of a 64-bit counter,
// its first output word in the high half. A pure function, so any thread or
// device kernel evaluates any counter. Pinned by "Philox: the reference's
// known answers".
constexpr uint64_t philox(uint32_t counter_lo, uint32_t counter_hi, uint32_t key)
{
    constexpr uint64_t k_multiplier = 0xD256D193U;
    constexpr uint32_t k_key_step   = 0x9E3779B9U;
    constexpr int      k_rounds     = 10;
    constexpr unsigned k_word_bits  = 32;
    for (int round = 0; round < k_rounds; ++round)
    {
        uint64_t const product = k_multiplier * counter_lo;
        counter_lo = static_cast<uint32_t>(product >> k_word_bits) ^ key ^ counter_hi;
        counter_hi = static_cast<uint32_t>(product);
        key += k_key_step;
    }
    return (static_cast<uint64_t>(counter_lo) << k_word_bits) | counter_hi;
}

// A round's Bernoulli row draw as a function of the position: position i of
// the candidate list is kept when the first Philox word of counter (i, round)
// under key `seed` is below `keep_below`, the fraction scaled to 2^32, so a
// fraction of one keeps every position and zero keeps none. The host
// sampler and the device draw kernels both evaluate it, so changing the
// generator, the counter or the comparison changes every model fit under it.
// Pinned by "BernoulliSampler: the philox draw keeps what its RowDraw keeps".
struct RowDraw
{
    uint32_t seed;
    uint32_t round;
    uint64_t keep_below;

    static constexpr RowDraw of(uint32_t seed, size_t round, float fraction)
    {
        constexpr double k_two_pow_32 = 4294967296.0;
        return {seed, static_cast<uint32_t>(round),
                static_cast<uint64_t>(static_cast<double>(fraction) * k_two_pow_32)};
    }

    constexpr bool has(uint32_t position) const
    {
        constexpr unsigned k_word_bits = 32;
        return (philox(position, round, seed) >> k_word_bits) < keep_below;
    }
};

// A round's minimal variance draw, as the host sampler and the device both
// evaluate it. Each run of k_run_rows positions takes the threshold at which
// min(1, score / threshold) sums to `fraction` times its length. Position i
// is kept when the RowDraw at that probability has it, and weight_at, one
// over the probability, multiplies a kept row's gradient and hessian.
// Changing any of these changes every model fit under the mvs sampler.
// Pinned by "MvsSampler: keeps by score over threshold and weighs by the
// inverse" and "CudaGrowers: a device MVS draw weighs as the host sampler".
struct MvsDraw
{
    static constexpr uint32_t k_run_rows           = 16384;
    static constexpr float    k_reg_from_gradients = -1.0F;

    uint32_t seed;
    uint32_t round;
    float    fraction;
    float    reg;

    static constexpr double hessian_weight_from(double abs_grad_sum, double hess_sum)
    {
        double const leaf_scale = hess_sum > 0.0 ? abs_grad_sum / hess_sum : 0.0;
        return leaf_scale * leaf_scale;
    }

    static constexpr float score(float grad, float hess, double hessian_weight)
    {
        double const g = grad;
        double const h = hess;
        return static_cast<float>(__builtin_sqrt((g * g) + (hessian_weight * h * h)));
    }

    // Zero for a position the draw drops.
    constexpr float weight_at(uint32_t position, float score, double threshold) const
    {
        float const probability =
            score < threshold ? static_cast<float>(score / threshold) : 1.0F;
        return RowDraw::of(seed, round, probability).has(position) ? 1.0F / probability
                                                                   : 0.0F;
    }
};

// What a row selection carries in place of its list, if anything.
using AnyRowDraw = std::variant<std::monostate, RowDraw, MvsDraw>;

} // namespace bonsai
