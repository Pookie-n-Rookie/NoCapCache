find_package(Threads REQUIRED)
add_library(nc_spsc INTERFACE)
target_include_directories(nc_spsc INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nc_spsc INTERFACE Threads::Threads)

add_executable(spsc_tests tests/spsc_tests.cpp)
target_link_libraries(spsc_tests PRIVATE nc_spsc nc_test_main)
add_test(NAME spsc_tests COMMAND spsc_tests)
