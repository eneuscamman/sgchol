# Get BUILD and INSTALL RPATHs
set(SGCHOL_INSTALL_RPATH_DIRS ${CMAKE_INSTALL_RPATH})
set(SGCHOL_BUILD_RPATH_DIRS   ${CMAKE_BUILD_RPATH})
list(APPEND SGCHOL_INSTALL_RPATH_DIRS ${CMAKE_INSTALL_PREFIX}/lib)
foreach(lib_dir ${OpenMP_CXX_LIB_DIRS})
  list(APPEND SGCHOL_INSTALL_RPATH_DIRS ${lib_dir})
  list(APPEND SGCHOL_BUILD_RPATH_DIRS ${lib_dir})
endforeach()

# Build the appropriate BLAS interface
if (SGCHOL_BLAS_INTERFACE STREQUAL "internal")
  add_subdirectory(limited_blas)
elseif (SGCHOL_BLAS_INTERFACE STREQUAL "MKL")
  add_subdirectory(blas_interface_mkl)
elseif (SGCHOL_BLAS_INTERFACE STREQUAL "Apple")
  add_subdirectory(macos_blas_interface)
else()
  message(FATAL_ERROR "SGCHOL_BLAS_INTERFACE must be internal, MKL, or Apple")
endif()

# Prep stuff in fileio directory
add_subdirectory(fileio)

# Build the libint interface library
add_subdirectory(libint_interface)

# Prep stuff in local_jk directory
add_subdirectory(local_jk)

# Set which .cpp files are used to build the sgchol library
file(GLOB SGCHOL_CPP_FILES *.cpp)
file(GLOB SGCHOL_FILEIO_CPP_FILES fileio/*.cpp)
list(APPEND SGCHOL_CPP_FILES ${SGCHOL_FILEIO_CPP_FILES})
file(GLOB SGCHOL_CONFIGED_FILEIO_CPP_FILES ${CONFIGED_SRC_DIR}/fileio/*.cpp)
list(APPEND SGCHOL_CPP_FILES ${SGCHOL_CONFIGED_FILEIO_CPP_FILES})
file(GLOB SGCHOL_BC_DETAIL_CPP_FILES bc_detail/*.cpp)
list(APPEND SGCHOL_CPP_FILES ${SGCHOL_BC_DETAIL_CPP_FILES})
file(GLOB SGCHOL_LOCAL_JK_CPP_FILES local_jk/*.cpp)
list(APPEND SGCHOL_CPP_FILES ${SGCHOL_LOCAL_JK_CPP_FILES})

# Build the library
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${SGCHOL_LIB_OUTPUT_DIR})
add_library(sgchol SHARED ${SGCHOL_CPP_FILES})
unset(CMAKE_LIBRARY_OUTPUT_DIRECTORY)
target_link_libraries(sgchol PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(sgchol PUBLIC sgchol_libint_interface)
if (APPLE)
else()
  target_link_options(sgchol PRIVATE "-Wl,--no-as-needed")
endif()

# link the appropriate BLAS interface
if (SGCHOL_BLAS_INTERFACE STREQUAL "internal")
  target_link_libraries(sgchol PRIVATE limited_blas)
elseif (SGCHOL_BLAS_INTERFACE STREQUAL "MKL")
  target_link_libraries(sgchol PRIVATE sgchol_mkl_interface)
elseif (SGCHOL_BLAS_INTERFACE STREQUAL "Apple")
  target_link_libraries(sgchol PRIVATE sgchol_accelerate_interface)
  target_link_libraries(sgchol PRIVATE ${BLAS_LIBRARIES})
else()
  message(FATAL_ERROR "SGCHOL_BLAS_INTERFACE must be internal, MKL, or Apple")
endif()

# Set the library RPATH
# This way, users don't have to put so much in their LD_LIBRARY_PATH.
set_target_properties(sgchol PROPERTIES INSTALL_RPATH "${SGCHOL_INSTALL_RPATH_DIRS}")
set_target_properties(sgchol PROPERTIES   BUILD_RPATH "${SGCHOL_BUILD_RPATH_DIRS}")

# make the library depend on the test data tarballs to ensure they get extracted
foreach(SGCHOL_TEST_DATA_TARGET ${SGCHOL_TEST_DATA_TARGETS})
  add_dependencies(sgchol ${SGCHOL_TEST_DATA_TARGET})
endforeach()

# Build the tests
add_subdirectory(tests)

install(TARGETS sgchol
        LIBRARY DESTINATION lib)

# get a list of all the header files
file(GLOB SGCHOL_HEADER_FILES *.hpp)

# install the header files in include/sgchol_detail
foreach(HEADER_FILE ${SGCHOL_HEADER_FILES})
  get_filename_component(HEADER_FILE_NAME ${HEADER_FILE} NAME)
  configure_file(${HEADER_FILE} ${SGCHOL_STAGE_INSTALL_DIR}/include/sgchol_detail/${HEADER_FILE_NAME} COPYONLY)
  install(FILES ${HEADER_FILE} DESTINATION include/sgchol_detail)
endforeach()

# install the primary header file
add_subdirectory(primary_header)

# Build the bctester executable
add_subdirectory(bctester)

# Set up for the cython interface
add_subdirectory(cython_interface)
