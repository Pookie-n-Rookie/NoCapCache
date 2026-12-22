add_executable(burst_bench bench/burst_bench.cpp)
target_link_libraries(burst_bench PRIVATE nc_shard nc_access nc_data)
