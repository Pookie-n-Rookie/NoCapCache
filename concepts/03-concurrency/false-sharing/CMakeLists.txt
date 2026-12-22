add_executable(fs_bench bench/fs_bench.cpp)
target_link_libraries(fs_bench PRIVATE nc_spsc nc_timing)
