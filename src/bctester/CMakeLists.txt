
# Build the executable
add_executable(bctester main.cpp)
target_link_libraries(bctester PRIVATE sgchol)

# Set the RPATH.
# This way, users don't have to put libint and openmp in their LD_LIBRARY_PATH.
set(RPATH_DIRS ${CMAKE_INSTALL_RPATH})
list(APPEND RPATH_DIRS ${CMAKE_INSTALL_PREFIX}/lib)
set_target_properties(bctester PROPERTIES INSTALL_RPATH "${RPATH_DIRS}")

install(TARGETS bctester DESTINATION bin)
