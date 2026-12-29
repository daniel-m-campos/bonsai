#pragma once

#include <cstddef>
#include <cstdint>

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

} // namespace bonsai
