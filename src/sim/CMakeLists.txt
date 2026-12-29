add_library(openarm_fast_sim SHARED openarm_kernel.cu openarm_c_api.cu)
target_include_directories(openarm_fast_sim PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/generated")
target_link_libraries(openarm_fast_sim PUBLIC CUDA::cudart)
target_compile_options(openarm_fast_sim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-lineinfo;--ptxas-options=-v>)
foreach(target IN ITEMS parity_openarm bench_openarm)
  add_executable(${target} ${target}.cu)
  target_link_libraries(${target} PRIVATE openarm_fast_sim)
endforeach()
