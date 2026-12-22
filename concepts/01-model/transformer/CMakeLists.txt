add_library(nc_engine STATIC src/engine.cpp src/engine_ref.cpp src/engine_avx2.cpp)
target_include_directories(nc_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nc_engine PUBLIC nc_weights nc_pagepool)
# Only this file may use AVX2; the rest of the program runs on any x86-64 CPU.
set_source_files_properties(src/engine_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")

add_executable(nc_parity src/parity_main.cpp)
target_link_libraries(nc_parity PRIVATE nc_engine)

add_executable(engine_tests tests/engine_tests.cpp)
target_link_libraries(engine_tests PRIVATE nc_engine nc_test_main)
target_include_directories(engine_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME engine_tests COMMAND engine_tests)

add_executable(engine_bench bench/engine_bench.cpp)
target_link_libraries(engine_bench PRIVATE nc_engine nc_timing)

add_executable(nc_eval_stream src/eval_stream_main.cpp)
target_link_libraries(nc_eval_stream PRIVATE nc_engine nc_timing)
