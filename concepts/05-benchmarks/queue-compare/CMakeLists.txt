find_package(Threads REQUIRED)
add_library(nc_mutexq INTERFACE)
target_include_directories(nc_mutexq INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nc_mutexq INTERFACE Threads::Threads)

add_executable(mutex_queue_tests tests/mutex_queue_tests.cpp)
target_link_libraries(mutex_queue_tests PRIVATE nc_mutexq nc_test_main)
add_test(NAME mutex_queue_tests COMMAND mutex_queue_tests)
set_tests_properties(mutex_queue_tests PROPERTIES TIMEOUT 60)  # a lost wake-up would otherwise hang forever

add_executable(queue_bench bench/queue_bench.cpp)
target_link_libraries(queue_bench PRIVATE nc_mutexq nc_spsc nc_timing)
