add_library(nc_oracle INTERFACE)
target_include_directories(nc_oracle INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Shared test entry point, linked into every test executable.
add_library(nc_test_main STATIC src/test_main.cpp)
target_link_libraries(nc_test_main PUBLIC nc_oracle)

# Self-tests for the oracle helpers.
add_executable(oracle_tests tests/oracle_tests.cpp)
target_link_libraries(oracle_tests PRIVATE nc_test_main)
add_test(NAME oracle_tests COMMAND oracle_tests)
