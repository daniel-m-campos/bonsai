#pragma once

#include "bonsai/row_draw.hpp"
#include "bonsai/types.hpp"
#include <vector>

namespace bonsai
{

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
