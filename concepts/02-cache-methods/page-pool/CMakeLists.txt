add_library(nc_pagepool STATIC src/page_pool.cpp)
target_include_directories(nc_pagepool PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(pagepool_tests tests/pagepool_tests.cpp)
target_link_libraries(pagepool_tests PRIVATE nc_pagepool nc_test_main)
add_test(NAME pagepool_tests COMMAND pagepool_tests)

# The benchmark drives the engine (which itself uses this pool), so it is a separate program.
add_executable(pagepool_bench bench/pagepool_bench.cpp)
target_link_libraries(pagepool_bench PRIVATE nc_engine nc_timing nc_data)
