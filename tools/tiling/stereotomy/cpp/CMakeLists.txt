cmake_minimum_required(VERSION 3.22)
project(stereotomy_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)

# 1. Laika C++ Geometry Kernel (laika_cpp: NurbsSurface, NurbsCurve, Plane, Xform, SpatialRTree, Closest, Mesh)
set(LAIKA_CPP_LOCAL "$ENV{LAIKA_CPP_LOCAL}" CACHE PATH "Local laika_cpp checkout")
if(NOT LAIKA_CPP_LOCAL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../build/_laika_ref/laika_cpp/CMakeLists.txt")
    set(LAIKA_CPP_LOCAL "${CMAKE_CURRENT_SOURCE_DIR}/../../../../build/_laika_ref/laika_cpp")
endif()

set(ENABLE_UNITY_BUILD OFF CACHE BOOL "" FORCE)
set(ENABLE_PCH OFF CACHE BOOL "" FORCE)
set(LAIKA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

if(LAIKA_CPP_LOCAL)
    message(STATUS "stereotomy_cpp: using local laika_cpp at ${LAIKA_CPP_LOCAL}")
    add_subdirectory("${LAIKA_CPP_LOCAL}" "${CMAKE_BINARY_DIR}/laika_cpp" EXCLUDE_FROM_ALL)
else()
    message(STATUS "stereotomy_cpp: fetching laika_cpp from GitHub")
    FetchContent_Declare(
        laika_cpp
        GIT_REPOSITORY https://github.com/petrasvestartas/laika_cpp.git
        GIT_TAG main
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(laika_cpp)
endif()

# Ensure all Laika static/object dependencies build with PIC for nanobind shared module
foreach(_tgt laika_core proto_objects libprotobuf)
    if(TARGET ${_tgt})
        set_target_properties(${_tgt} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
endforeach()

# 2. Pure C++23 stereotomy core library built on Laika kernel
add_library(stereotomy_core STATIC
    polyhedron.cpp
    polibrick.cpp
    brick_pattern.cpp
    sota_tiling.cpp
    vault_factories.cpp
    exporters.cpp
)
target_include_directories(stereotomy_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(stereotomy_core PUBLIC
    laika_core
    $<TARGET_OBJECTS:proto_objects>
    libprotobuf
)
if(UNIX AND NOT APPLE)
    target_link_libraries(stereotomy_core PUBLIC pthread)
endif()
if(NOT MSVC)
    target_compile_options(stereotomy_core PRIVATE -O3 -Wall -Wextra)
endif()

# 3. Standalone C++ test executable
add_executable(test_stereotomy_cpp test_stereotomy_cpp.cpp)
target_link_libraries(test_stereotomy_cpp PRIVATE stereotomy_core)
if(NOT MSVC)
    target_compile_options(test_stereotomy_cpp PRIVATE -O3)
endif()

# 4. Python nanobind bindings (_stereotomy_cpp)
option(STEREOTOMY_BUILD_PYTHON "Build nanobind Python bindings" ON)
if(STEREOTOMY_BUILD_PYTHON)
    find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
    )
    list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(
        _stereotomy_cpp
        NOMINSIZE
        bindings.cpp
    )
    target_link_libraries(_stereotomy_cpp PRIVATE stereotomy_core)
    if(NOT MSVC)
        target_compile_options(_stereotomy_cpp PRIVATE -O3)
    endif()
    set_target_properties(_stereotomy_cpp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
    )
endif()
