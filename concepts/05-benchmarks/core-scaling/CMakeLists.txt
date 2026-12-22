add_executable(scale_bench bench/scale_bench.cpp)
target_link_libraries(scale_bench PRIVATE nc_shard nc_access nc_data)
