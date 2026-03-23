# FILEPATH: <cmake/OpenMPSetup.cmake>

# This file contains cmake instructions to find OpenMP
# and to determine the directory containing its libraries.

# find OpenMP
find_package(OpenMP REQUIRED)
message(STATUS "OpenMP_CXX_LIBRARIES: ${OpenMP_CXX_LIBRARIES}")

# get the directory containing the OpenMP libraries
set(OpenMP_CXX_LIB_DIRS)
foreach(lib ${OpenMP_CXX_LIBRARIES})
  get_filename_component(lib_dir ${lib} DIRECTORY)
  list(APPEND OpenMP_CXX_LIB_DIRS ${lib_dir})
  #if (OpenMP_CXX_LIB_DIR)
  #  if (NOT lib_dir STREQUAL OpenMP_CXX_LIB_DIR)
  #    message(FATAL_ERROR "OpenMP libraries are in different directories: ${OpenMP_CXX_LIB_DIR} and ${lib_dir}")
  #  endif()
  #else()
  #  set(OpenMP_CXX_LIB_DIR ${lib_dir})
  #endif()
endforeach()
message(STATUS "OpenMP_CXX_LIB_DIRS: ${OpenMP_CXX_LIB_DIRS}")
