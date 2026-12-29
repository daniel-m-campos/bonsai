#pragma once

#include <string>

namespace bonsai
{

struct SamplerConfig
{
    float subsample  = 1.0F;
    float top_rate   = 0.2F; // goss: fraction kept by |grad|
    float other_rate = 0.1F; // goss: fraction of total sampled from the rest
    // bernoulli: "philox" draws by counter, "mt19937" as releases to 2.13 did
    std::string generator = "philox";

    bool operator==(SamplerConfig const &) const = default;
};

} // namespace bonsai
