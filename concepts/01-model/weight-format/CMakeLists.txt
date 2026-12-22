add_library(nc_weights STATIC src/weights.cpp)
target_include_directories(nc_weights PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(nc_weights_dump src/dump_main.cpp)
target_link_libraries(nc_weights_dump PRIVATE nc_weights)

add_executable(weights_tests tests/weights_tests.cpp)
target_link_libraries(weights_tests PRIVATE nc_weights nc_test_main)
add_test(NAME weights_tests COMMAND weights_tests)
