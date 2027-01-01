#pragma once

#include "bonsai/bin_store.hpp"
#include "bonsai/dataset.hpp"
#include "bonsai/grower.hpp"
#include "bonsai/objective_traits.hpp"
#include "bonsai/split.hpp"
#include "bonsai/types.hpp"
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>

namespace bonsai
{

// True when this build carries the CUDA backend AND a usable device is
// present. cuda_depthwise is registered in every build; only training
// needs this to be true (invariants: stub-trains-nothing-predicts-anywhere).
bool cuda_available();

// Select the CUDA device for subsequent device work on the CALLING thread
// (parallel.device_id). 0 selects the default device when one
// exists and is a no-op otherwise, so the config default changes nothing on
// GPU-less hosts (graceful degradation intact); a nonzero id is validated
// against the visible device count, and out-of-range or a CUDA-less build
// throws ConfigError. Placement only: model bits are unaffected.
void cuda_select_device(uint32_t device_id);

// The CUDA ingest transaction: bins raw features on the device against
// host-fitted cuts and returns the resident plane Dataset::bin carries, or
// nullptr (the caller stays on the host fill) when the build has no backend,
// no device is present, or a feature's bins exceed the shared-memory ceiling
// grow would refuse anyway. Bin ids match the host fill (invariants:
// device-binning-byte-identity).
std::shared_ptr<IngestPlane const> cuda_ingest(detail::ColumnBatch const &batch,
                                               BinMappers const          &mappers);
std::shared_ptr<IngestPlane const> cuda_ingest(features_view     X,
                                               BinMappers const &mappers);

// A device-resident, row-major float32 matrix: the DLPack payload of a
// cupy/torch/jax caller, or cuda_upload's copy. bonsai reads it during the
// fit and the ingest and retains nothing beyond the shared_ptr it returned.
struct DeviceMatrix
{
    float const *data    = nullptr;
    size_t       n_rows  = 0;
    size_t       n_feats = 0;
};

// A device as this process's CUDA memory pool counts it, in bytes: `reserved`
// is taken from the driver, `allocated` is the part in live buffers, and the
// rest is freed blocks the pool keeps for the next buffer. Zero without the
// backend, a device, or memory pools. Selects the device on the calling
// thread, as cuda_select_device does.
struct DeviceMemory
{
    size_t allocated = 0;
    size_t reserved  = 0;
};
DeviceMemory cuda_memory(uint32_t device_id);

// Returns the blocks no live buffer uses to the driver; Datasets and models
// are untouched (invariants: device-empty-cache-returns-idle-bytes).
void cuda_empty_cache(uint32_t device_id);

// Copies n floats device to host: the labels and weights of a device-resident
// caller, which bonsai keeps on the host like every other Dataset's.
void cuda_download(float const *src, size_t n, float *dst);

// Uploads a host matrix for the fit and the bin below, or returns nullptr
// when the backend, the device, its shared-memory ceiling at max_bin, or
// free device memory (the matrix may take half of it) declines the copy.
std::shared_ptr<DeviceMatrix const> cuda_upload(features_view X, size_t max_bin);

// Fits cuts on the device over the same row sample as BinMappers::fit, bit
// for bit (invariants: device-cuts-bit-identical).
BinMappers cuda_fit_mappers(DeviceMatrix const      &X,
                            std::vector<std::string> feature_names,
                            BinMapperConfig const &cfg, BinEdges const &bin_edges = {});

// Bins a device-resident matrix in place with cuda_ingest's kernel and cuts
// (invariants: device-binning-byte-identity). It never declines: there is
// no host copy to bin instead, and a host grower reads bins from the plane.
std::shared_ptr<IngestPlane const> cuda_ingest_device(DeviceMatrix const &X,
                                                      BinMappers const   &mappers);

// HistogramEngine that offloads histogram construction to the GPU
// (src/cuda/histogram_engine.cu; a throwing stub backs it when built
// without BONSAI_CUDA). Cells are int64 fixed point: a device fit is
// bit-reproducible on one device and build, and matches the CPU engine's
// float cells to tolerance (invariants: cuda-training-bit-reproducible).
class CudaHistogramEngine
{
  public:
    CudaHistogramEngine();
    ~CudaHistogramEngine();
    CudaHistogramEngine(CudaHistogramEngine &&) noexcept;
    CudaHistogramEngine &operator=(CudaHistogramEngine &&) noexcept;
    CudaHistogramEngine(CudaHistogramEngine const &)            = delete;
    CudaHistogramEngine &operator=(CudaHistogramEngine const &) = delete;

    // --- HistogramEngine concept (required): begin_tree stages the per-tree
    // gradient upload. populate is the concept's per-node fill, which this
    // engine does not implement: its nodes are built on the device, and a
    // tree the device cannot hold is refused rather than moved to the host
    // (invariants: device-oversized-tree-refuses-not-falls-back).
    void begin_tree(Dataset const &ds, floats_view grad, floats_view hess);
    void populate(Dataset const &ds, floats_view grad, floats_view hess,
                  SplitInput &split_input, std::span<feature_id_t const> selected);

    // --- GPULevelEngine (optional). Level histograms stay on the device,
    // keyed by the node's index in the grower's frontier ("slot"); splits are
    // found on the device and only decisions and child sums cross the bus.
    // Growers gate on the concept, not on the engine's name (invariants:
    // device-grower-by-engine-type). LeafStamp, ResidentNode and finalize_tree
    // are the ResidentTreeEngine part both planes share, with the resident_*
    // calls further down.

    // One child-level derivation: the smaller child's histogram builds from
    // its device row segment; the larger derives on-device as parent minus
    // smaller. Rows never cross the bus: partition_level wrote the segments.
    struct LevelOp
    {
        uint32_t parent_slot;
        uint32_t small_slot;
        uint32_t large_slot;
    };

    // One split's routing: partition the parent slot's row segment into the
    // children, stably (left rows keep ascending order, then right rows).
    struct PartitionOp
    {
        uint32_t     parent_slot;
        uint32_t     left_slot;
        uint32_t     right_slot;
        feature_id_t feature_id;
        bin_id_t     bin_id;
        bool         default_left;
    };

    struct LeafStamp
    {
        uint32_t  slot;
        node_id_t node_id;
    };

    // One flattened tree node the device-resident epilogue walks in bin space
    // to fuse the per-row score update. Internal
    // nodes carry the split (feature, bin, missing routing, children); leaves
    // carry the contribution and the fence a renewed value is clamped into.
    // Dense trees map their nodes one-to-one; oblivious trees synthesize the
    // perfect-tree numbering, children 2i+1 / 2i+2
    // (invariants: perfect-tree-numbering-one-scheme).
    struct ResidentNode
    {
        feature_id_t feature_id   = 0;
        bin_id_t     split_bin    = 0;
        node_id_t    left         = 0;
        node_id_t    right        = 0;
        float        value        = 0.0F;
        double       lo           = -std::numeric_limits<double>::infinity();
        double       hi           = std::numeric_limits<double>::infinity();
        bool         default_left = false;
        bool         is_leaf      = false;
    };

    // Starts this tree on the device: builds the root histogram into slot 0
    // and fills root.sums/row_count. Throws ConfigError when the device cannot
    // hold the tree (a feature's bins exceed the shared-memory budget), naming
    // the limit and the host-plane remedy. A `draw` stages the plane rows it
    // keeps in place of root's list, an MvsDraw weighing the kept rows'
    // gradients as well, and throws std::logic_error unless the resident
    // objective is armed.
    void begin_root(Dataset const &ds, floats_view grad, floats_view hess,
                    SplitInput &root, std::span<feature_id_t const> selected,
                    AnyRowDraw const &draw);
    // Records final leaf assignment for every row in the given slots'
    // segments (call before the level advances past them).
    void stamp_leaves(std::span<LeafStamp const> stamps);
    // Routes every split slot's rows into its children on the device;
    // child_counts receives (n_left, n_right) per op, the only partition
    // data that returns to the host.
    void partition_level(Dataset const &ds, std::span<PartitionOp const> ops,
                         std::span<uint32_t> child_counts);
    // Populates the smaller children and makes the child level current. The
    // find that follows writes the larger ones (parent minus smaller, exact).
    void advance_level(Dataset const &ds, std::span<LevelOp const> ops);
    // Last level of a tree: children are leaves, their histograms unread;
    // performs only the segment-layout flip that stamping depends on.
    void advance_layout_only();
    // Tree epilogue, engine-owned: maps the resident
    // per-row leaf assignment through node_values on device and downloads
    // values and leaf ids in two bulk copies.
    void finalize_tree(std::span<float const> node_values, std::span<float> values,
                       std::span<node_id_t> leaf_ids);
    // Best split per frontier node from the current level's device
    // histograms; child_sums receives the winning cut's (left, right) totals,
    // 2 cells per node. level[i] corresponds to slot i.
    void find_splits_many(Dataset const &ds, TreeConfig const &config,
                          std::span<SplitInput const> level, std::span<SplitOutput> out,
                          std::span<NodeTotals> child_sums);
    // Levelwise: ONE split for the whole frontier, chosen to maximize the gain
    // summed across all nodes and feasible for every node. out is filled with
    // that split for every slot, and child_sums with each node's (left, right)
    // totals at that cut; they seed the children's SplitInput.sums, which the
    // next level's find reads. Enables ObliviousGrower<CudaHistogramEngine>.
    // `level_directions` is HistogramLevelSplitFinder::find's: the device
    // scores a cut by the host finder's rule, so both planes choose the same
    // one ("matches CPU under a monotone constraint").
    void find_level_split(Dataset const &ds, TreeConfig const &config,
                          std::span<SplitInput const> level, std::span<SplitOutput> out,
                          std::span<NodeTotals> child_sums,
                          std::span<int const>  level_directions);

    // --- GPULeafEngine. Best-first growth expands one leaf at a time, so this
    // plane keeps a per-tree histogram slot pool instead of the level plane's
    // ping-pong. The host keeps the gain heap and every decision; per split
    // only a partition op goes up and the counts, splits and sums come down.

    // One heap pop's routing: partition the popped leaf's row segment into
    // two adjacent subranges at the same offset of the other row buffer, so
    // no sibling's rows move; build_children also queues the smaller child's
    // histogram behind the partition.
    struct LeafPartOp
    {
        uint32_t     parent_slot;
        feature_id_t feature_id;
        bin_id_t     bin_id;
        bool         default_left;
        bool         build_children = false;
    };

    // What one partition produced. Both counts nonzero means the split stands
    // and the children own the named slots; a zero count means the partition
    // emptied one side and no slot was taken (the caller demotes the split
    // back to a leaf, and the parent keeps its slot and segment). The smaller
    // child, and its segment, are derivable from the counts and slot_offsets/
    // slot_counts. Equal counts favor the left child, host and device alike
    // (smaller-child-tie-break-agrees).
    struct LeafRound
    {
        uint32_t left_slot   = 0;
        uint32_t right_slot  = 0;
        uint32_t left_count  = 0;
        uint32_t right_count = 0;
    };

    // Opens the tree's slot pool and builds the root into slot 0, filling
    // root.sums/row_count. Throws ConfigError when the histogram or the pool
    // budget cannot hold the tree, naming the limit and the host-plane
    // remedy. A `draw` stages the root's rows as begin_root's does.
    void leaf_begin_root(Dataset const &ds, TreeConfig const &config, floats_view grad,
                         floats_view hess, SplitInput &root,
                         std::span<feature_id_t const> selected,
                         AnyRowDraw const             &draw);
    // Routes one leaf's rows into two adjacent subranges of its own segment.
    LeafRound leaf_split(Dataset const &ds, LeafPartOp const &op);
    // Best split for the root alone or one sibling pair, nodes[i] held in pool
    // slot slots[i]; child_sums gets each winner's (left, right) totals.
    void leaf_find(Dataset const &ds, TreeConfig const &config,
                   std::span<SplitInput const> nodes, std::span<uint32_t const> slots,
                   std::span<SplitOutput> out, std::span<NodeTotals> child_sums);
    // Records final leaf assignment for every row in the given slots'
    // segments; a leaf's segment never moves again, so the tree epilogue can
    // stamp them all at once.
    void leaf_stamp(std::span<LeafStamp const> stamps);

    // --- Device-resident objective, under resident-objective-eligibility.
    // resident_begin uploads labels, weights and seed scores once and returns
    // false when the objective or the capacity does not hold, leaving the
    // caller on the host path. The labels and the seed scores are the
    // Dataset's n x n_targets row-major block (a vector at width 1), held on
    // the device as n_targets columns; resident_select names the column the
    // next tree derives its gradients from and fuses its leaves into, column
    // 0 until called, so a K-target round is K selects and K trees over one
    // arming (pins: "a K-target resident fit matches K resident fits").
    // resident_end downloads every column back into the row-major block so
    // the host copy is authoritative again.
    bool resident_begin(Dataset const &ds, DeviceObjective objective,
                        std::span<float const> initial_scores, float learning_rate);
    void resident_select(size_t target);
    // The leaf plane's arming: the level plane's gate plus the leaf plane's
    // own, applied once per fit over EVERY feature and the full leaf budget.
    // Feature subsampling can only narrow a tree's demand, so an arming that
    // passes this bound leaves no tree able to fail the per-tree test; a
    // config that would only fit per tree simply never arms.
    bool resident_begin_leaf(Dataset const &ds, TreeConfig const &config,
                             DeviceObjective        objective,
                             std::span<float const> initial_scores,
                             float                  learning_rate);
    bool resident_armed() const;
    // Fuses the finished tree into the resident scores; a renewal objective
    // first renews the leaves on the device and returns the value per node
    // index, empty otherwise (invariants: device-leaf-renewal-matches-host).
    // Weighted rows renew by the host's rule wherever each weight is exact on its
    // leaf's fixed-point grid (invariants: device-weighted-renewal-selects-as-host).
    std::vector<float> resident_finalize(std::span<ResidentNode const> nodes);
    void               resident_end(std::span<float> scores_out);
    // Model shrinkage on the selected column: each score becomes
    // anchor + factor * (score - anchor), the host's arithmetic
    // (invariants: device-shrinkage-matches-host).
    void resident_shrink(float factor, float anchor);
    void eval_shrink(float factor, float anchor);

    // The validation plane: eval_begin adopts the rows' device plane in place
    // or uploads them retiled, with the labels when the kind has a device
    // loss and the view-length seed scores, once per fit; false when the
    // mirror is not u8 (and any prior arming is dropped). eval_accumulate
    // walks the finished tree there by view position; with a device loss it
    // returns the round's loss (at most 8 KiB moved), else scores_out. A
    // K-target validation set hands its n x K seed block and is held as K
    // columns; it arms only with a device loss, eval_select names the column
    // the next walk adds into and scores, and the loss comes back per column
    // (pins: "a K-target validation round runs on the device").
    bool                 eval_begin(Dataset const &valid, DeviceObjective objective,
                                    std::span<float const> initial_scores);
    void                 eval_select(size_t target);
    std::optional<float> eval_accumulate(std::span<ResidentNode const> nodes, float lr,
                                         std::span<float> scores_out);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

static_assert(HistogramEngine<CudaHistogramEngine>);
static_assert(GPULevelEngine<CudaHistogramEngine>);
static_assert(GPULeafEngine<CudaHistogramEngine>);

} // namespace bonsai
