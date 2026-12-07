cmake_minimum_required(VERSION 3.20)
project(mada_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
endif()

include(FetchContent)

# 1. Python & nanobind
find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
)
list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
find_package(nanobind CONFIG REQUIRED)

# 2. Eigen3
set(EIGEN3_INCLUDE_DIR "" CACHE PATH "Path to Eigen3 include directory")
if(NOT EIGEN3_INCLUDE_DIR)
    find_package(Eigen3 3.3 QUIET NO_MODULE)
    if(TARGET Eigen3::Eigen)
        get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    endif()
endif()
if(NOT EIGEN3_INCLUDE_DIR)
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
        GIT_SHALLOW TRUE
    )
    FetchContent_Populate(eigen)
    set(EIGEN3_INCLUDE_DIR "${eigen_SOURCE_DIR}")
endif()

# 3. CGAL (header-only) & Boost headers
set(CGAL_INCLUDE_DIR "" CACHE PATH "Path to CGAL include directory")
set(BOOST_INCLUDE_DIR "" CACHE PATH "Path to Boost include directory")
if(NOT BOOST_INCLUDE_DIR)
    find_path(BOOST_HEADERS_DIR boost/config.hpp)
    set(BOOST_INCLUDE_DIR "${BOOST_HEADERS_DIR}")
endif()
if(NOT BOOST_INCLUDE_DIR)
    message(FATAL_ERROR "CGAL needs the Boost headers: install them (apt install libboost-dev, brew install boost) "
                        "or pass -DBOOST_INCLUDE_DIR=<path>")
endif()
if(NOT CGAL_INCLUDE_DIR)
    FetchContent_Declare(
        cgal_hdr
        URL https://github.com/CGAL/cgal/releases/download/v6.1.1/CGAL-6.1.1.zip
    )
    FetchContent_Populate(cgal_hdr)
    set(CGAL_INCLUDE_DIR "${cgal_hdr_SOURCE_DIR}/include")
endif()

# 4. geometry-central (Crane lab: SignedHeatSolver, SignpostIntrinsicTriangulation, GeodesicAlgorithmExact)
FetchContent_Declare(
    geometry_central
    GIT_REPOSITORY https://github.com/nmwsharp/geometry-central.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)
FetchContent_GetProperties(geometry_central)
if(NOT geometry_central_POPULATED)
    FetchContent_Populate(geometry_central)
endif()

file(GLOB GC_SOURCES
    "${geometry_central_SOURCE_DIR}/src/numerical/*.cpp"
    "${geometry_central_SOURCE_DIR}/src/surface/*.cpp"
    "${geometry_central_SOURCE_DIR}/src/utilities/*.cpp"
)
list(FILTER GC_SOURCES EXCLUDE REGEX "(meshio|rich_surface_mesh_data|simple_polygon_mesh|flip_geodesics|mesh_ray_tracer|knn|unit_vector3)\\.cpp$")

add_library(gc_static STATIC ${GC_SOURCES})
target_include_directories(gc_static PUBLIC
    "${geometry_central_SOURCE_DIR}/include"
    "${EIGEN3_INCLUDE_DIR}"
)
if(NOT MSVC)
    target_compile_options(gc_static PRIVATE -O3 -w -include cstdint)
endif()

# 5. GeometryCollective boundary-first-flattening (compiled directly against Eigen3 via bff_eigen_shim)
FetchContent_Declare(
    bff_upstream
    GIT_REPOSITORY https://github.com/GeometryCollective/boundary-first-flattening.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)
FetchContent_GetProperties(bff_upstream)
if(NOT bff_upstream_POPULATED)
    FetchContent_Populate(bff_upstream)
endif()

file(GLOB BFF_LIB_SOURCES
    "${bff_upstream_SOURCE_DIR}/deps/rectangle-bin-pack/GuillotineBinPack.cpp"
    "${bff_upstream_SOURCE_DIR}/deps/rectangle-bin-pack/SkylineBinPack.cpp"
    "${bff_upstream_SOURCE_DIR}/deps/rectangle-bin-pack/Rect.cpp"
    "${bff_upstream_SOURCE_DIR}/src/mesh/*.cpp"
    "${bff_upstream_SOURCE_DIR}/src/project/*.cpp"
)
add_library(bff_static STATIC ${BFF_LIB_SOURCES})
target_include_directories(bff_static PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/bff_eigen_shim"
    "${bff_upstream_SOURCE_DIR}/include"
    "${bff_upstream_SOURCE_DIR}/deps/rectangle-bin-pack"
    "${EIGEN3_INCLUDE_DIR}"
)
if(NOT MSVC)
    target_compile_options(bff_static PRIVATE -O3 -w -include cstdint)
endif()

# 6. Clipper2 (the plan polygons of the quad-brick layer: unions, cuts and offsets)
FetchContent_Declare(
    clipper2
    GIT_REPOSITORY https://github.com/AngusJohnson/Clipper2.git
    GIT_TAG Clipper2_1.5.4
    GIT_SHALLOW TRUE
)
FetchContent_GetProperties(clipper2)
if(NOT clipper2_POPULATED)
    FetchContent_Populate(clipper2)
endif()
set(CLIPPER2_DIR "${clipper2_SOURCE_DIR}/CPP/Clipper2Lib")

# 7. _mada_cpp nanobind extension module
nanobind_add_module(
    _mada_cpp
    NOMINSIZE
    shell_cgal.cpp
    shm_bff_bridge.cpp
    tiler_gjk.cpp
    nurbs_catalan.cpp
    quad_brick_layer.cpp
    "${CLIPPER2_DIR}/src/clipper.engine.cpp"
    "${CLIPPER2_DIR}/src/clipper.offset.cpp"
    "${CLIPPER2_DIR}/src/clipper.rectclip.cpp"
    bindings.cpp
    bind_shell.cpp
    bind_fields.cpp
    bind_tiles.cpp
    bind_nurbs.cpp
    bind_quad_bricks.cpp
)
target_compile_definitions(_mada_cpp PRIVATE
    CGAL_HEADER_ONLY=1
    CGAL_DISABLE_ROUNDING_MATH_CHECK=1
    BOOST_ALL_NO_LIB=1
    BOOST_ALL_DYN_LINK=0
    CGAL_DISABLE_GMP=1
    CGAL_USE_BOOST_MP=1
)
target_include_directories(_mada_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/bff_eigen_shim"
    "${bff_upstream_SOURCE_DIR}/include"
    "${geometry_central_SOURCE_DIR}/include"
    "${EIGEN3_INCLUDE_DIR}"
    "${CGAL_INCLUDE_DIR}"
    "${CLIPPER2_DIR}/include"
)
if(BOOST_INCLUDE_DIR)
    target_include_directories(_mada_cpp PRIVATE "${BOOST_INCLUDE_DIR}")
endif()
target_link_libraries(_mada_cpp PRIVATE gc_static bff_static)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(_mada_cpp PRIVATE OpenMP::OpenMP_CXX)
endif()
if(NOT MSVC)
    target_compile_options(_mada_cpp PRIVATE -O3)
endif()

set_target_properties(_mada_cpp PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
)

# 8. typed stubs beside the module (_mada_cpp.pyi): signatures with numpy shapes and docstrings for editors and help()
nanobind_add_stub(
    _mada_cpp_stub
    MODULE _mada_cpp
    OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/../_mada_cpp.pyi"
    PYTHON_PATH "${CMAKE_CURRENT_SOURCE_DIR}/.."
    DEPENDS _mada_cpp
)
