add_executable(metrics_bench bench/metrics_bench.cpp)
target_link_libraries(metrics_bench PRIVATE nc_shard)
