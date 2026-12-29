cmake_minimum_required(VERSION 3.24)
project(openarm_metamorphysics LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)

set(B4_DIR "/home/devrajput/metamorphysics-mmp/bullet4" CACHE PATH "Path to official bulletphysics/bullet4 checkout")
set(MMP_UPSTREAM_DIR "/home/devrajput/metamorphysics-mmp/upstream" CACHE PATH "Path to official bulletphysics/metamorphysics checkout")
set(TDS_DIR "/home/devrajput/metamorphysics-mmp/tiny-differentiable-simulator" CACHE PATH "Path to official tiny-differentiable-simulator checkout")

option(OPENARM_MMP_BUILD_SIM "Build Task 2 fast CUDA OpenArm+GL45 simulator" ON)
option(OPENARM_MMP_BUILD_RL "Build Task 4 single-CUDA-graph mmp_ppo trainer" ON)

if(OPENARM_MMP_BUILD_SIM AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/sim/CMakeLists.txt)
    add_subdirectory(src/sim)
endif()
if(OPENARM_MMP_BUILD_RL AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/rl/CMakeLists.txt)
    add_subdirectory(src/rl)
endif()
