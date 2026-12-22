add_library(nc_data STATIC src/csv.cpp src/event_file.cpp src/convert.cpp)
target_include_directories(nc_data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(nc_convert src/convert_main.cpp)
target_link_libraries(nc_convert PRIVATE nc_data)

add_executable(merge_check bench/merge_check.cpp)
target_link_libraries(merge_check PRIVATE nc_data)

add_executable(data_tests tests/data_tests.cpp)
target_link_libraries(data_tests PRIVATE nc_data nc_test_main)
add_test(NAME data_tests COMMAND data_tests)
