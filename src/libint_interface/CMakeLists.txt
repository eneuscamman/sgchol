
# Find all the .c files
file(GLOB LIBINT_INTERFACE_CPP_FILES *.cpp)

# Build the library
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${SGCHOL_LIB_OUTPUT_DIR})
add_library(sgchol_libint_interface SHARED ${LIBINT_INTERFACE_CPP_FILES})
unset(CMAKE_LIBRARY_OUTPUT_DIRECTORY)
target_include_directories(sgchol_libint_interface PRIVATE ${Libint_INCLUDE_DIR})
target_include_directories(sgchol_libint_interface PRIVATE ${EIGEN3_INCLUDE_DIR})
target_include_directories(sgchol_libint_interface PRIVATE ${Boost_INCLUDE_DIRS})
target_link_libraries(sgchol_libint_interface PRIVATE ${Libint_LIBRARIES})
target_link_libraries(sgchol_libint_interface PRIVATE ${OpenMP_CXX_LIBRARIES})

# Set the library RPATH.
# This way, users don't have to put libint and openmp in their LD_LIBRARY_PATH.
set(RPATH_DIRS)
list(APPEND RPATH_DIRS ${Libint_LIB_DIR})
foreach(lib_dir ${OpenMP_CXX_LIB_DIRS})
  list(APPEND RPATH_DIRS ${lib_dir})
endforeach()
set_target_properties(sgchol_libint_interface PROPERTIES INSTALL_RPATH "${RPATH_DIRS}")
set_target_properties(sgchol_libint_interface PROPERTIES   BUILD_RPATH "${RPATH_DIRS}")
unset(RPATH_DIRS)

install(TARGETS sgchol_libint_interface
        LIBRARY DESTINATION lib)

configure_file(li_interface.hpp ${SGCHOL_STAGE_INSTALL_DIR}/include/sgchol_detail/libint_interface/li_interface.hpp COPYONLY)
install(FILES li_interface.hpp DESTINATION include/sgchol_detail/libint_interface)
