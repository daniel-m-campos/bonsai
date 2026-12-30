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
    // mvs: the hessian's weight in a row's score; -1 derives it each round
    float mvs_reg = -1.0F;

    bool operator==(SamplerConfig const &) const = default;
};

} // namespace bonsai
