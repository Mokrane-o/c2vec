cmake_minimum_required(VERSION 3.13)
project(c2rvv LANGUAGES C CXX)

# Always export compile_commands.json so Clang tooling can discover the build
# configuration on any machine that configures this repo.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export compile commands" FORCE)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Configuration options for RVV
set(SEW "" CACHE STRING "Standard Element Width (SEW) for RVV vectors")
set(LMUL "" CACHE STRING "Length Multiplier (LMUL) for RVV vectors")

if(NOT SEW OR "$ENV{MAKELEVEL}" STREQUAL "")
    message(STATUS "Prompting for RVV SEW.")
    execute_process(
        COMMAND /bin/sh -c "val=''; while [ -z \"$val\" ]; do read -p 'Enter RVV SEW (e.g. 16,32,64): ' val < /dev/tty; done; echo \$val"
        OUTPUT_VARIABLE _SEW_INPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    set(SEW ${_SEW_INPUT} CACHE STRING "Standard Element Width (SEW) for RVV vectors" FORCE)
endif()

if(NOT LMUL OR "$ENV{MAKELEVEL}" STREQUAL "")
    message(STATUS "Prompting for RVV LMUL.")
    execute_process(
        COMMAND /bin/sh -c "val=''; while [ -z \"$val\" ]; do read -p 'Enter RVV LMUL (e.g. 1,2,4,8): ' val < /dev/tty; done; echo \$val"
        OUTPUT_VARIABLE _LMUL_INPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    set(LMUL ${_LMUL_INPUT} CACHE STRING "Length Multiplier (LMUL) for RVV vectors" FORCE)
endif()

message(STATUS "RVV Configuration: SEW=${SEW}, LMUL=${LMUL}")
message(STATUS "To change configuration non-interactively: ./cmake.sh -DSEW=<value> -DLMUL=<value>")
message(STATUS "To reset to defaults: ./cmake.sh")

# Define preprocessor macros for the configuration
add_definitions(-DRVV_SEW=${SEW} -DRVV_LMUL=${LMUL})

# 1. Automatically find LLVM and Clang on the system
# CONFIG mode looks for LLVMConfig.cmake and ClangConfig.cmake
find_package(LLVM REQUIRED CONFIG)
find_package(Clang REQUIRED CONFIG)

# 2. Pull in the system's LLVM configuration
# This sets up include paths and definitions (like -D__STDC_CONSTANT_MACROS)
add_definitions(${LLVM_DEFINITIONS})
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
link_directories(${LLVM_LIBRARY_DIRS})

# 3. Define your internal include directory (for your .h files)
include_directories(include)

# 4. Automatically find all source files in the directories
file(GLOB MAIN_SOURCES src/*.cc)
file(GLOB_RECURSE CORE_SOURCES src/core/*.cc)
file(GLOB_RECURSE UTILS_SOURCES src/utils/*.cc src/utils/*.cpp)

# Exclude rvv_math_generator.cc from main sources
list(REMOVE_ITEM MAIN_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/rvv_math_generator.cc)

set(SOURCES 
    ${MAIN_SOURCES}
    ${CORE_SOURCES}
    ${UTILS_SOURCES}
)

# Build the rvv_math_generator
add_executable(rvv_math_generator src/rvv_math_generator.cc)
target_include_directories(rvv_math_generator PRIVATE include)

# Generate rvv_math.h
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_SOURCE_DIR}/include/utils/rvv_math.h
    COMMAND rvv_math_generator --sew ${SEW} --lmul ${LMUL} > ${CMAKE_CURRENT_SOURCE_DIR}/include/utils/rvv_math.h
    DEPENDS rvv_math_generator
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
)

add_custom_target(generate_rvv_math DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/include/utils/rvv_math.h)

# 5. Create the executable
add_executable(c2rvv ${SOURCES})

# Ensure rvv_math.h is generated before building c2rvv
add_dependencies(c2rvv generate_rvv_math)

# Keep a machine-local compile database at the repo root so Clang tooling can
# auto-detect it from source files anywhere in the tree.
if(CMAKE_EXPORT_COMPILE_COMMANDS)
    add_custom_command(TARGET c2rvv POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_BINARY_DIR}/compile_commands.json
            ${CMAKE_SOURCE_DIR}/compile_commands.json
        COMMENT "Syncing compile_commands.json to repo root")
endif()

# 6. Link against the system Clang/LLVM libraries
# 'clang-cpp' links the unified Clang shared library
# 'LLVM' links the core LLVM components
target_link_libraries(c2rvv PRIVATE
    clang-cpp
    LLVM
)

# Optional: Print the versions found for debugging
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
add_executable(stride_detector tools/general_stride_detector.cc)
target_link_libraries(stride_detector PRIVATE clang-cpp LLVM)
