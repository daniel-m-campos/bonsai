
#include "bonsai/config/errors.hpp"
#include "bonsai/cuda/histogram_engine.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace bonsai
{

namespace
{

[[noreturn]] void throw_unavailable()
{
    throw std::runtime_error(
        "cuda_depthwise requires a build with -DBONSAI_CUDA=ON (make "
        "build-cuda); this binary was built without the CUDA backend");
}

} // namespace

bool cuda_available()
{
    return false;
}

void cuda_select_device(uint32_t device_id)
{
    if (device_id != 0)
    {
        throw ConfigError("parallel.device_id " + std::to_string(device_id) +
                          " requires a CUDA build (-DBONSAI_CUDA=ON); this "
                          "binary was built without the CUDA backend");
    }
}

struct CudaHistogramEngine::Impl
{
};

CudaHistogramEngine::CudaHistogramEngine() : impl_(std::make_unique<Impl>()) {}
CudaHistogramEngine::~CudaHistogramEngine()                               = default;
CudaHistogramEngine::CudaHistogramEngine(CudaHistogramEngine &&) noexcept = default;
CudaHistogramEngine &
CudaHistogramEngine::operator=(CudaHistogramEngine &&) noexcept = default;

void CudaHistogramEngine::begin_tree(Dataset const & /*ds*/, floats_view /*grad*/,
                                     floats_view /*hess*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::populate(Dataset const & /*ds*/, floats_view /*grad*/,
                                   floats_view /*hess*/, SplitInput & /*split_input*/,
                                   std::span<feature_id_t const> /*selected*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::begin_root(Dataset const & /*ds*/, floats_view /*grad*/,
                                     floats_view /*hess*/, SplitInput & /*root*/,
                                     std::span<feature_id_t const> /*selected*/,
                                     AnyRowDraw const & /*draw*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::stamp_leaves(std::span<LeafStamp const> /*stamps*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::partition_level(Dataset const & /*ds*/,
                                          std::span<PartitionOp const> /*ops*/,
                                          std::span<uint32_t> /*child_counts*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::advance_level(Dataset const & /*ds*/,
                                        std::span<LevelOp const> /*ops*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::advance_layout_only() {}

void CudaHistogramEngine::finalize_tree(std::span<float const> /*node_values*/,
                                        std::span<float> /*values*/,
                                        std::span<node_id_t> /*leaf_ids*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::find_splits_many(Dataset const & /*ds*/,
                                           TreeConfig const & /*config*/,
                                           std::span<SplitInput const> /*level*/,
                                           std::span<SplitOutput> /*out*/,
                                           std::span<NodeTotals> /*child_sums*/)
{
    throw_unavailable();
}

std::shared_ptr<IngestPlane const> cuda_ingest(detail::ColumnBatch const & /*batch*/,
                                               BinMappers const & /*mappers*/)
{
    return nullptr;
}

std::shared_ptr<IngestPlane const> cuda_ingest(features_view /*X*/,
                                               BinMappers const & /*mappers*/)
{
    return nullptr;
}

void cuda_download(float const * /*src*/, size_t /*n*/, float * /*dst*/)
{
    throw_unavailable();
}

DeviceMemory cuda_memory(uint32_t device_id)
{
    cuda_select_device(device_id);
    return {};
}

void cuda_empty_cache(uint32_t device_id)
{
    cuda_select_device(device_id);
}

std::shared_ptr<DeviceMatrix const> cuda_upload(features_view /*X*/, size_t /*max_bin*/)
{
    return nullptr;
}

BinMappers cuda_fit_mappers(
    DeviceMatrix const & /*X*/,
    std::vector<
        std::string> /*feature_names*/, // NOLINT(performance-unnecessary-value-param)
    BinMapperConfig const & /*cfg*/, BinEdges const & /*bin_edges*/)
{
    throw_unavailable();
}

std::shared_ptr<IngestPlane const> cuda_ingest_device(DeviceMatrix const & /*X*/,
                                                      BinMappers const & /*mappers*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::find_level_split(Dataset const & /*ds*/,
                                           TreeConfig const & /*config*/,
                                           std::span<SplitInput const> /*level*/,
                                           std::span<SplitOutput> /*out*/,
                                           std::span<NodeTotals> /*child_sums*/,
                                           std::span<int const> /*level_directions*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::leaf_begin_root(Dataset const & /*ds*/,
                                          TreeConfig const & /*config*/,
                                          floats_view /*grad*/, floats_view /*hess*/,
                                          SplitInput & /*root*/,
                                          std::span<feature_id_t const> /*selected*/,
                                          AnyRowDraw const & /*draw*/)
{
    throw_unavailable();
}

CudaHistogramEngine::LeafRound
CudaHistogramEngine::leaf_split(Dataset const & /*ds*/, LeafPartOp const & /*op*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::leaf_find(Dataset const & /*ds*/,
                                    TreeConfig const & /*config*/,
                                    std::span<SplitInput const> /*nodes*/,
                                    std::span<uint32_t const> /*slots*/,
                                    std::span<SplitOutput> /*out*/,
                                    std::span<NodeTotals> /*child_sums*/)
{
    throw_unavailable();
}

void CudaHistogramEngine::leaf_stamp(std::span<LeafStamp const> /*stamps*/)
{
    throw_unavailable();
}

bool CudaHistogramEngine::resident_begin(Dataset const & /*ds*/,
                                         DeviceObjective /*objective*/,
                                         std::span<float const> /*initial_scores*/,
                                         float /*learning_rate*/)
{
    return false;
}

bool CudaHistogramEngine::resident_begin_leaf(Dataset const & /*ds*/,
                                              TreeConfig const & /*config*/,
                                              DeviceObjective /*objective*/,
                                              std::span<float const> /*initial_scores*/,
                                              float /*learning_rate*/)
{
    return false;
}

bool CudaHistogramEngine::resident_armed() const
{
    return false;
}

void CudaHistogramEngine::resident_select(size_t /*target*/) {}

std::vector<float>
CudaHistogramEngine::resident_finalize(std::span<ResidentNode const> /*nodes*/)
{
    return {};
}

void CudaHistogramEngine::resident_end(std::span<float> /*scores_out*/) {}

void CudaHistogramEngine::resident_shrink(float /*factor*/, float /*anchor*/) {}

void CudaHistogramEngine::eval_shrink(float /*factor*/, float /*anchor*/) {}

bool CudaHistogramEngine::eval_begin(Dataset const & /*valid*/,
                                     DeviceObjective /*objective*/,
                                     std::span<float const> /*initial_scores*/)
{
    return false;
}

void CudaHistogramEngine::eval_select(size_t /*target*/) {}

std::optional<float>
CudaHistogramEngine::eval_accumulate(std::span<ResidentNode const> /*nodes*/,
                                     float /*lr*/, std::span<float> /*scores_out*/)
{
    return std::nullopt;
}

} // namespace bonsai
