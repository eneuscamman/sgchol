# Minimum required CMake version
cmake_minimum_required(VERSION 3.12)

# Project name
project(sgchol LANGUAGES C CXX)

# Set the default build type to Release
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)

# Enable testing
enable_testing()

# Print soruce and binary directories
message(STATUS "Source directory: ${CMAKE_SOURCE_DIR}")
message(STATUS "Binary directory: ${CMAKE_BINARY_DIR}")

# Create directory for configured source files
set(CONFIGED_SRC_DIR ${CMAKE_BINARY_DIR}/sgchol_configured_src)
file(MAKE_DIRECTORY ${CONFIGED_SRC_DIR})

# Create directory for staging some things for install
set(SGCHOL_STAGE_INSTALL_DIR ${CMAKE_BINARY_DIR}/sgchol_stage_install)
file(MAKE_DIRECTORY ${SGCHOL_STAGE_INSTALL_DIR})
file(MAKE_DIRECTORY ${SGCHOL_STAGE_INSTALL_DIR}/lib)
file(MAKE_DIRECTORY ${SGCHOL_STAGE_INSTALL_DIR}/include)
file(MAKE_DIRECTORY ${SGCHOL_STAGE_INSTALL_DIR}/python_module)

# Create a directory to build libraries into whose name is long enough to ensure RPATH replacement works
set(SGCHOL_LIB_OUTPUT_DIR ${SGCHOL_STAGE_INSTALL_DIR}/lib/aaa)
string(LENGTH "${CMAKE_INSTALL_PREFIX}/lib/aaa" SGCHOL_LIB_OUT_LEN_MIN)
string(LENGTH "${SGCHOL_LIB_OUTPUT_DIR}" SGCHOL_LIB_OUT_LEN_ACT)
while (${SGCHOL_LIB_OUT_LEN_ACT} LESS_EQUAL ${SGCHOL_LIB_OUT_LEN_MIN})
  set(SGCHOL_LIB_OUTPUT_DIR "${SGCHOL_LIB_OUTPUT_DIR}a")
  string(LENGTH "${SGCHOL_LIB_OUTPUT_DIR}" SGCHOL_LIB_OUT_LEN_ACT)
endwhile()
unset(SGCHOL_LIB_OUT_LEN_ACT)
unset(SGCHOL_LIB_OUT_LEN_MIN)
file(MAKE_DIRECTORY ${SGCHOL_LIB_OUTPUT_DIR})

# Create directory for running python tests in
set(SGCHOL_PYTHON_TEST_DIR ${CMAKE_BINARY_DIR}/sgchol_python_tests)
file(MAKE_DIRECTORY ${SGCHOL_PYTHON_TEST_DIR})

# Set up for OpenMP
include(cmake/OpenMPSetup.cmake)

# Set C compiler flags
set(CMAKE_C_FLAGS_DEBUG "-g")
set(CMAKE_C_FLAGS_RELEASE "-O3")

# Set C++ compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

# Add OpenMP include directory to the include path
include_directories(${OpenMP_CXX_INCLUDE_DIRS})

# Ensure compilers generate position independent code as some of the libraries are shared
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find bash, cp, echo, find, and wc executables
find_program(BASH_EXEC bash REQUIRED)
find_program(  CP_EXEC   cp REQUIRED)
find_program(ECHO_EXEC echo REQUIRED)
find_program(FIND_EXEC find REQUIRED)
find_program(  WC_EXEC   wc REQUIRED)

# On macOS, find tool for editing RPATH
if(APPLE)
  find_program(INSTALL_NAME_TOOL_EXEC install_name_tool REQUIRED)
endif()

# Find Python3 interpreter
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# Set up for BLAS
include(cmake/BLASSetup.cmake)

# Find Boost (needed by libint)
find_package(Boost REQUIRED)
message(STATUS "Found Boost: ${Boost_INCLUDE_DIRS}")

# Find Eigen3 (needed by libint)
find_package(Eigen3 REQUIRED)
message(STATUS "Found Eigen3 include directory: ${EIGEN3_INCLUDE_DIR}")

# Find Libint
include(cmake/FindLibint.cmake)

# Have CMake untar the test data files before running tests that need them
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/test_data_files)
file(GLOB SGCHOL_TEST_DATA_TARBALLS ${CMAKE_SOURCE_DIR}/test_data_files/*.tar.bz2)
set(SGCHOL_TEST_DATA_TARGETS "")
foreach(SGCHOL_TEST_DATA_TARBALL ${SGCHOL_TEST_DATA_TARBALLS})
  get_filename_component(SGCHOL_TEST_DATA_TARBALL_NAME ${SGCHOL_TEST_DATA_TARBALL} NAME)
  message(STATUS "Setting up custom target to extract tarball: ${SGCHOL_TEST_DATA_TARBALL_NAME}")
  list(APPEND SGCHOL_TEST_DATA_TARGETS ${SGCHOL_TEST_DATA_TARBALL_NAME}.DataExtractTarget)
  add_custom_target(${SGCHOL_TEST_DATA_TARBALL_NAME}.DataExtractTarget
      COMMAND ${CMAKE_COMMAND} -E tar xjf ${SGCHOL_TEST_DATA_TARBALL}
      DEPENDS                             ${SGCHOL_TEST_DATA_TARBALL}
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/test_data_files)
endforeach()

# go to subdirectories and build what is there
add_subdirectory(src)
