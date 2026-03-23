
# Get the build directory where we will put the configured files
set(SGCHOL_CYTHON_BUILD_DIR ${CMAKE_BINARY_DIR}/sgchol_cython_build)
file(MAKE_DIRECTORY ${SGCHOL_CYTHON_BUILD_DIR})

# Set some variables that will be used in file configuration
set(SGCHOL_CYTHON_ARCH_FLAG_LINE "")
set(SGCHOL_CYTHON_RUNTIME_LIB_LINE "runtime_library_dirs=['${SGCHOL_LIB_OUTPUT_DIR}'],")
if(APPLE)
  if (CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    set(SGCHOL_CYTHON_ARCH_FLAG_LINE "export ARCHFLAGS=\"-arch x86_64\"")
  elseif (CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    set(SGCHOL_CYTHON_ARCH_FLAG_LINE "export ARCHFLAGS=\"-arch arm64\"")
  else()
    message(FATAL_ERROR "Unrecognized macOS architecture: ${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  set(SGCHOL_CYTHON_RUNTIME_LIB_LINE "extra_link_args=['-Wl,-rpath,${SGCHOL_LIB_OUTPUT_DIR}'],")
endif()

# Configure the files used to build the cython-based python module
configure_file(setup.py.in    ${SGCHOL_CYTHON_BUILD_DIR}/setup.py    @ONLY)
configure_file(build.sh.in    ${SGCHOL_CYTHON_BUILD_DIR}/build.sh    @ONLY)
configure_file(update_rpath.cmake.in ${SGCHOL_CYTHON_BUILD_DIR}/update_rpath.cmake @ONLY)
configure_file(cxx_interface.cpp ${SGCHOL_CYTHON_BUILD_DIR}/cxx_interface.cpp COPYONLY)
configure_file(py_interface.pyx  ${SGCHOL_CYTHON_BUILD_DIR}/py_interface.pyx  COPYONLY)
if (APPLE)
  configure_file(update_rpath_macos.sh.in ${SGCHOL_CYTHON_BUILD_DIR}/update_rpath_macos.sh @ONLY)
endif()

# tell cmake to build the cython module
add_custom_command(OUTPUT ${SGCHOL_STAGE_INSTALL_DIR}/python_module/sgchol.so
                  COMMAND ${BASH_EXEC} build.sh
                  DEPENDS cxx_interface.cpp py_interface.pyx setup.py.in build.sh.in sgchol
                  WORKING_DIRECTORY ${SGCHOL_CYTHON_BUILD_DIR})
add_custom_target(sgchol_cython ALL DEPENDS ${SGCHOL_STAGE_INSTALL_DIR}/python_module/sgchol.so)

# Put the python module in the appropriate install subdirectory
install(FILES ${SGCHOL_STAGE_INSTALL_DIR}/python_module/sgchol.so DESTINATION python_module)

# After the installation, update the RPATH of the python module.
install(SCRIPT ${SGCHOL_CYTHON_BUILD_DIR}/update_rpath.cmake)
