cmake_minimum_required(VERSION 3.24)
# CUDA compiler detection initializes the architecture if it is still unset.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
project(openarm_metamorphysics LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

set(B4_DIR "/home/devrajput/metamorphysics-mmp/bullet4" CACHE PATH "Path to official bulletphysics/bullet4 checkout")
set(MMP_UPSTREAM_DIR "/home/devrajput/metamorphysics-mmp/upstream" CACHE PATH "Path to official bulletphysics/metamorphysics checkout")
set(TDS_DIR "/home/devrajput/metamorphysics-mmp/tiny-differentiable-simulator" CACHE PATH "Path to official tiny-differentiable-simulator checkout")

option(OPENARM_MMP_BUILD_SIM "Build Task 2 fast CUDA OpenArm+GL45 simulator" ON)
option(OPENARM_MMP_BUILD_RL "Build Task 4 single-CUDA-graph mmp_ppo trainer" ON)

if(OPENARM_MMP_BUILD_SIM)
    add_subdirectory(src/sim)
endif()
if(OPENARM_MMP_BUILD_RL)
    add_subdirectory(src/rl)
endif()
