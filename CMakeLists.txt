cmake_minimum_required(VERSION 3.13)
project(c2vec LANGUAGES C CXX)

set(VECTOR_BACKEND "RVV" CACHE STRING "Vector backend: RVV or SVE")
set_property(CACHE VECTOR_BACKEND PROPERTY STRINGS RVV SVE)
string(TOUPPER "${VECTOR_BACKEND}" VECTOR_BACKEND)
if(VECTOR_BACKEND STREQUAL "RVV")
    set(CONVERTER_TARGET c2rvv)
elseif(VECTOR_BACKEND STREQUAL "SVE")
    set(CONVERTER_TARGET c2sve)
    add_compile_definitions(C2VEC_TARGET_SVE=1)
else()
    message(FATAL_ERROR "VECTOR_BACKEND must be RVV or SVE")
endif()

# Always export compile_commands.json so Clang tooling can discover the build
# configuration on any machine that configures this repo.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export compile commands" FORCE)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Configuration options for RVV
if(NOT DEFINED SEW OR SEW STREQUAL "")
    set(SEW 32 CACHE STRING "Standard Element Width (SEW) for RVV vectors" FORCE)
else()
    set(SEW "${SEW}" CACHE STRING "Standard Element Width (SEW) for RVV vectors")
endif()

if(NOT DEFINED LMUL OR LMUL STREQUAL "")
    set(LMUL 1 CACHE STRING "Length Multiplier (LMUL) for RVV vectors" FORCE)
else()
    set(LMUL "${LMUL}" CACHE STRING "Length Multiplier (LMUL) for RVV vectors")
endif()

message(STATUS "Vector backend: ${VECTOR_BACKEND}, SEW=${SEW}, LMUL=${LMUL}")
if(VECTOR_BACKEND STREQUAL "SVE" AND NOT LMUL STREQUAL "1")
    message(FATAL_ERROR "SVE has no LMUL register groups; configure with -DLMUL=1")
endif()
if(NOT SEW MATCHES "^(16|32|64)$")
    message(FATAL_ERROR "SEW must be 16, 32, or 64")
endif()
message(STATUS "Override with: cmake .. -DSEW=<value> -DLMUL=<value>")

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
if(VECTOR_BACKEND STREQUAL "RVV")
    list(REMOVE_ITEM CORE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/core/sve_generator.cc)
endif()

# Exclude rvv_math_generator.cc from main sources
list(REMOVE_ITEM MAIN_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/rvv_math_generator.cc)

set(SOURCES 
    ${MAIN_SOURCES}
    ${CORE_SOURCES}
    ${UTILS_SOURCES}
)

if(VECTOR_BACKEND STREQUAL "RVV")
    # Build the rvv_math_generator
    add_executable(rvv_math_generator src/rvv_math_generator.cc)
    target_include_directories(rvv_math_generator PRIVATE include)

    # Generate rvv_math.h in the build directory
    set(RVV_MATH_HEADER "${CMAKE_BINARY_DIR}/rvv_math.h")
    add_custom_command(
        OUTPUT "${RVV_MATH_HEADER}"
        COMMAND rvv_math_generator --sew ${SEW} --lmul ${LMUL} > "${RVV_MATH_HEADER}"
        DEPENDS rvv_math_generator
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
        VERBATIM
    )

    add_custom_target(generate_rvv_math DEPENDS "${RVV_MATH_HEADER}")
endif()

configure_file(include/utils/sve_math.h ${CMAKE_BINARY_DIR}/sve_math.h COPYONLY)

# 5. Create the executable
add_executable(${CONVERTER_TARGET} ${SOURCES})
target_compile_definitions(${CONVERTER_TARGET} PRIVATE C2VEC_TOOL_NAME="${CONVERTER_TARGET}")

# Ensure rvv_math.h is generated before building c2rvv
if(VECTOR_BACKEND STREQUAL "RVV")
    target_include_directories(${CONVERTER_TARGET} PRIVATE "${CMAKE_BINARY_DIR}")
    add_dependencies(${CONVERTER_TARGET} generate_rvv_math)
endif()

# Keep a machine-local compile database at the repo root so Clang tooling can
# auto-detect it from source files anywhere in the tree.
if(CMAKE_EXPORT_COMPILE_COMMANDS)
    add_custom_command(TARGET ${CONVERTER_TARGET} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_BINARY_DIR}/compile_commands.json
            ${CMAKE_SOURCE_DIR}/compile_commands.json
        COMMENT "Syncing compile_commands.json to repo root")
endif()

# 6. Link against the system Clang/LLVM libraries
# 'clang-cpp' links the unified Clang shared library
# 'LLVM' links the core LLVM components
target_link_libraries(${CONVERTER_TARGET} PRIVATE
    clang-cpp
    LLVM
)

# Optional: Print the versions found for debugging
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
add_executable(stride_detector tools/general_stride_detector.cc)
target_link_libraries(stride_detector PRIVATE clang-cpp LLVM)

include(CTest)
if(BUILD_TESTING AND VECTOR_BACKEND STREQUAL "RVV" AND SEW STREQUAL "16")
    find_package(Python3 QUIET COMPONENTS Interpreter)
    find_program(RVV_TEST_CLANG NAMES clang-14 clang)
    if(Python3_Interpreter_FOUND AND RVV_TEST_CLANG)
        add_test(NAME rvv_fp16_copy_sizes
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/rvv/test_fp16_copy_sizes.py
                --tool $<TARGET_FILE:${CONVERTER_TARGET}> --clang ${RVV_TEST_CLANG})
    endif()
endif()

if(BUILD_TESTING AND VECTOR_BACKEND STREQUAL "SVE")
    add_executable(sve_generator_probe tests/sve/generator_probe.cc src/codegen_config.cc)
    target_link_libraries(sve_generator_probe PRIVATE LLVM)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    find_program(SVE_TEST_CLANG NAMES clang-14 clang)
    if(Python3_Interpreter_FOUND AND SVE_TEST_CLANG)
        add_test(NAME sve_shared_pipeline
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/sve/test_sve.py
                --tool $<TARGET_FILE:${CONVERTER_TARGET}> --clang ${SVE_TEST_CLANG}
                --probe $<TARGET_FILE:sve_generator_probe>)
    endif()
endif()
