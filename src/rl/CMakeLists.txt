if(NOT TARGET mmp_ppo)
  # The upstream learner enables BF16 only when given CUTLASS headers.
  option(OPENARM_FETCH_CUTLASS "Download pinned CUTLASS headers for BF16" ON)
  if(NOT MMP_PPO_CUTLASS AND DEFINED ENV{MMP_PPO_CUTLASS})
    set(MMP_PPO_CUTLASS "$ENV{MMP_PPO_CUTLASS}")
  endif()
  if(NOT MMP_PPO_CUTLASS AND OPENARM_FETCH_CUTLASS)
    include(FetchContent)
    FetchContent_Declare(cutlass
      URL https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.9.0
      URL_HASH SHA256=9d64fe4f29d02b040ee43907b20710e2951c75a9e42c0353fff3428d160ed3a5
      SOURCE_SUBDIR headers-only)
    FetchContent_MakeAvailable(cutlass)
    set(MMP_PPO_CUTLASS "${cutlass_SOURCE_DIR}" CACHE PATH "CUTLASS source for mmp_ppo" FORCE)
  endif()
  if(MMP_PPO_CUTLASS AND NOT EXISTS "${MMP_PPO_CUTLASS}/include/cutlass/cutlass.h")
    message(FATAL_ERROR "Invalid MMP_PPO_CUTLASS: ${MMP_PPO_CUTLASS}")
  endif()
  add_subdirectory("${B4_DIR}/extras/mmp_ppo" "${CMAKE_CURRENT_BINARY_DIR}/mmp_ppo")
endif()

add_library(openarm_task SHARED openarm_task_mdp.cu openarm_surrogate.cu)
target_link_libraries(openarm_task PUBLIC CUDA::cudart)
target_compile_options(openarm_task PRIVATE -lineinfo)
foreach(program openarm_ppo_graph ppo_parity_probe task4_checks)
  add_executable(${program} ${program}.cu)
  target_link_libraries(${program} PRIVATE openarm_task mmp_ppo)
  target_compile_options(${program} PRIVATE -lineinfo)
endforeach()

if(TARGET openarm_fast_sim)
  target_compile_definitions(openarm_ppo_graph PRIVATE OPENARM_WITH_SIM)
  target_link_libraries(openarm_ppo_graph PRIVATE openarm_fast_sim)
endif()
