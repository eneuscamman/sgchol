
# Build the serial MKL interface library
add_library(sgchol_mkl_ser_interface SHARED serial_interface.cpp)
target_compile_options(sgchol_mkl_ser_interface PRIVATE "SHELL:${MKL_COMP_FLAGS}")
target_link_options(sgchol_mkl_ser_interface PRIVATE "SHELL:${STATIC_MKL_LINK_FLAGS}")

# Build the full MKL interface library
add_library(sgchol_mkl_interface SHARED interface.cpp)
target_compile_options(sgchol_mkl_interface PRIVATE "SHELL:${MKL_COMP_FLAGS}")
target_link_options(sgchol_mkl_interface PRIVATE "SHELL:${SHARED_MKL_LINK_FLAGS}")
target_link_libraries(sgchol_mkl_interface PUBLIC sgchol_mkl_ser_interface)

# make sure the library can find MKL at runtime
set(SGCHOL_MKL_INTERFACE_INSTALL_RPATH_DIRS "${SGCHOL_INSTALL_RPATH_DIRS}")
list(APPEND SGCHOL_MKL_INTERFACE_INSTALL_RPATH_DIRS "${MKL_SHARED_LIB_DIR}")
set_target_properties(sgchol_mkl_interface PROPERTIES INSTALL_RPATH "${SGCHOL_MKL_INTERFACE_INSTALL_RPATH_DIRS}")
set_target_properties(sgchol_mkl_interface PROPERTIES   BUILD_RPATH "${MKL_SHARED_LIB_DIR}")

# tell cmake where to put the library when installing
install(TARGETS sgchol_mkl_interface sgchol_mkl_ser_interface
        LIBRARY DESTINATION lib)
