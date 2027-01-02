#pragma once

#include "bonsai/row_draw.hpp"
#include "bonsai/types.hpp"
#include <cstddef>
#include <numeric>
#include <span>
#include <vector>

namespace bonsai
{

// Every row of a Dataset in order, [0, size), the one list a Dataset gives.
class RowView
{
  public:
    static RowView all(size_t n_rows)
    {
        RowView view;
        view.size_ = n_rows;
        return view;
    }

    size_t size() const
    {
        return size_;
    }

    static constexpr bool is_identity()
    {
        return true;
    }

    void materialize_into(std::vector<row_id_t> &out) const
    {
        out.resize(size_);
        std::iota(out.begin(), out.end(), row_id_t{0});
    }

    std::vector<row_id_t> materialize() const
    {
        std::vector<row_id_t> out;
        materialize_into(out);
        return out;
    }

    // The values of every row, `width` per row.
    std::vector<float> gather(std::span<float const> values, size_t width = 1) const
    {
        auto const block = values.first(size_ * width);
        return {block.begin(), block.end()};
    }

  private:
    size_t size_ = 0;
};

// A RowView's positions as row ids, which are the same numbers.
class RowIndex
{
  public:
    explicit RowIndex(RowView const &view) : size_(view.size()) {}

    size_t size() const
    {
        return size_;
    }

    row_id_t operator[](size_t position) const
    {
        return static_cast<row_id_t>(position);
    }

  private:
    size_t size_ = 0;
};

// What a fill may assume about a row list beyond the ids themselves.
// `identity` is true only when the list is exactly [0, n_rows), which lets
// the fills read bins and gradients at the row's position and skip the
// gather.
struct RowShape
{
    bool identity = false;
};

// A row list plus its shape: the grow seam's one argument. Converts from a
// bare span so "just these rows, assume nothing" stays a one-liner.
//
// A selection built from a draw states the list as the plane rows the draw
// keeps and carries no ids. Only an engine that stages rows itself and scores
// the rows outside the draw can take one, so the booster makes one in a
// resident round alone and the device refuses it otherwise
// (invariants: device-row-draw-keeps-the-host-rows).
struct RowSelection
{
    row_index_view rows  = {};
    RowShape       shape = {};
    AnyRowDraw     draw  = {};

    template <typename Draw> static RowSelection of(Draw const &draw)
    {
        RowSelection selection;
        selection.draw = draw;
        return selection;
    }

    RowSelection() = default;
    // NOLINTBEGIN(google-explicit-constructor)
    RowSelection(row_index_view r) : rows(r) {}
    RowSelection(std::vector<row_id_t> const &r) : rows(r) {}
    // NOLINTEND(google-explicit-constructor)
    RowSelection(row_index_view r, RowShape s) : rows(r), shape(s) {}
};

} // namespace bonsai
