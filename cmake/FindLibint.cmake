# FILEPATH: <cmake/FindLibint.cmake>

# This file contains cmake instructions to find libint2 library and headers.
# The user is expected to set the LIBINT_ROOT environment variable to the
# installation prefix of libint2. This script will then search for the
# libint2.hpp header file and the libint2 library in the include and lib
# directories of the installation prefix, respectively.

# first check if the LIBINT_ROOT environment variable is set
if(NOT DEFINED ENV{LIBINT_ROOT})
  message(FATAL_ERROR "LIBINT_ROOT environment variable is not defined")
endif()

# find the libint2 include directory
find_path(Libint_INCLUDE_DIR libint2.hpp
          HINTS $ENV{LIBINT_ROOT}/include
          NO_DEFAULT_PATH)
if(NOT Libint_INCLUDE_DIR)
  message(FATAL_ERROR "Failed to find libint header directory")
endif()
message(STATUS "Found libint include directory: ${Libint_INCLUDE_DIR}")

# find the libint2 library
find_library(Libint_LIBRARIES int2
             HINTS $ENV{LIBINT_ROOT}/lib $ENV{LIBINT_ROOT}/lib64
             NO_DEFAULT_PATH)
if(NOT Libint_LIBRARIES)
  message(FATAL_ERROR "Failed to find libint2 library")
endif()
message(STATUS "Found libint2 library: ${Libint_LIBRARIES}")

# get the directory containing the libint2 library
get_filename_component(Libint_LIB_DIR ${Libint_LIBRARIES} DIRECTORY)
