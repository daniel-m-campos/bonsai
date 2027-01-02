#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

#include "bonsai/types.hpp"
#include "grower_impl.hpp"

using namespace bonsai; // NOLINT
namespace gd = bonsai::grower_detail;

namespace
{

// Which rows the routing visited. A flag per row rather than a list: the walk
// is parallel and each row writes its own slot.
std::vector<char> visited(size_t n_rows, std::vector<row_id_t> const &sampled)
{
    std::vector<char> seen(n_rows, 0);
    gd::for_each_unsampled(n_rows, sampled, [&](row_id_t r) { seen[r] = 1; });
    return seen;
}

} // namespace

TEST_CASE("for_each_unsampled: a sampled fit routes the whole complement",
          "[grower][unsampled]")
{
    // The rows the sampler dropped are exactly the rows still owed this
    // tree's value.
    auto const seen = visited(10, {1, 4, 5, 9});
    CHECK(seen == std::vector<char>{1, 0, 1, 1, 0, 0, 1, 1, 1, 0});
}

TEST_CASE("for_each_unsampled: nothing is owed when the sampler kept everything",
          "[grower][unsampled]")
{
    auto const seen = visited(6, {0, 1, 2, 3, 4, 5});
    CHECK(seen == std::vector<char>(6, 0));
}
