include(Catch)

add_executable(bonsai_tests
    unit/test_bin_mapper.cpp
    unit/test_bin_mappers.cpp
    unit/test_dataset.cpp
    unit/test_multi_output_booster.cpp
    unit/test_row_view.cpp
    unit/test_csv.cpp
    unit/test_histogram.cpp
    unit/test_dense_tree.cpp
    unit/test_oblivious_tree.cpp
    unit/test_shap.cpp
    unit/test_shap_paths.cpp
    unit/test_predict_binned.cpp
    unit/test_monotone.cpp
    unit/test_split_node.cpp
    unit/test_split_level.cpp
    unit/test_grower.cpp
    unit/test_feature_sampling.cpp
    unit/test_leafwise_grower.cpp
    unit/test_oblivious_grower.cpp
    unit/test_sampler.cpp
    unit/test_objective.cpp
    unit/test_objective_traits.cpp
    unit/test_objective_dispatch.cpp
    unit/test_booster.cpp
    unit/test_predict_walk.cpp
    unit/test_cli_pipeline.cpp
    unit/test_eval_baseline.cpp
    unit/test_task.cpp
    unit/test_metric.cpp
    unit/test_typelist.cpp
    unit/test_parallel.cpp
    unit/test_populate.cpp
    unit/test_untouched.cpp
    unit/test_partition.cpp
    unit/test_demote.cpp
    unit/test_unsampled.cpp
    unit/test_make_booster.cpp
    unit/test_toml.cpp
    unit/test_model_io.cpp
    unit/test_model_shrink.cpp
    unit/test_ingest_plane.cpp
    unit/test_cut_order.cpp
)

# Compiled in every build; the [cuda] cases SKIP at runtime when no usable
# CUDA device is present (cuda_available()). test_cuda_predict.cpp also
# carries the decline cases, which run everywhere else.
target_sources(bonsai_tests PRIVATE unit/test_cuda_grower.cpp)
target_sources(bonsai_tests PRIVATE unit/test_cuda_resident.cpp)
target_sources(bonsai_tests PRIVATE unit/test_cuda_predict.cpp)
target_sources(bonsai_tests PRIVATE unit/test_cuda_shap.cpp)
target_sources(bonsai_tests PRIVATE unit/test_cuda_mapper_fit.cpp)

target_link_libraries(bonsai_tests PRIVATE
    bonsai_data
    bonsai_io
    bonsai_tree
    bonsai_split
    bonsai_objective
    bonsai_sampler
    bonsai_booster
    bonsai_registry
    bonsai_config
    bonsai_cli
    bonsai_warnings
    Catch2::Catch2WithMain
)

target_include_directories(bonsai_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    # grower_detail internals (level_step/grower_impl): the demote guard is
    # control-plane logic only reachable deterministically by direct call.
    ${CMAKE_SOURCE_DIR}/src
)

target_compile_definitions(bonsai_tests PRIVATE
    BONSAI_TESTS_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data"
)

# Catch2 exits 4 when every selected test case SKIPs (e.g. the CUDA parity
# cases on a host without a usable device); tell ctest that means skipped,
# not failed.
catch_discover_tests(bonsai_tests PROPERTIES SKIP_RETURN_CODE 4)
