add_library(nc_shard STATIC src/shard_server.cpp)
target_include_directories(nc_shard PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nc_shard PUBLIC nc_engine nc_timing nc_spsc)

add_executable(shard_tests tests/shard_tests.cpp)
target_link_libraries(shard_tests PRIVATE nc_shard nc_test_main)
add_test(NAME shard_tests COMMAND shard_tests)
