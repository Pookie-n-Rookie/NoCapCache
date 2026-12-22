add_library(nc_timing STATIC src/clock.cpp)
target_include_directories(nc_timing PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(timing_tests tests/timing_tests.cpp)
target_link_libraries(timing_tests PRIVATE nc_timing nc_test_main)
add_test(NAME timing_tests COMMAND timing_tests)

add_executable(clock_overhead bench/clock_overhead.cpp)
target_link_libraries(clock_overhead PRIVATE nc_timing)

add_executable(noise_bench bench/noise_bench.cpp)
target_link_libraries(noise_bench PRIVATE nc_timing)
