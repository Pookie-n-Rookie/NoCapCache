add_library(nc_access INTERFACE)
target_include_directories(nc_access INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(access_tests tests/access_tests.cpp)
target_link_libraries(access_tests PRIVATE nc_access nc_test_main)
add_test(NAME access_tests COMMAND access_tests)

add_executable(cliff_bench bench/cliff_bench.cpp)
target_link_libraries(cliff_bench PRIVATE nc_access nc_engine nc_timing nc_data)
