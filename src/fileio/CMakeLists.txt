
# set the locations where python scripts can be found
file(MAKE_DIRECTORY ${CONFIGED_SRC_DIR}/scripts)
set(INSTALL_LOCATION_OF_PYTHON_SCRIPTS ${CMAKE_INSTALL_PREFIX}/scripts)
set(  BUILD_LOCATION_OF_PYTHON_SCRIPTS ${CONFIGED_SRC_DIR}/scripts)

# configure the source files related to fileio
file(MAKE_DIRECTORY ${CONFIGED_SRC_DIR}/fileio)
configure_file(python_stuff_to_cnfg.cpp.in ${CONFIGED_SRC_DIR}/fileio/python_stuff_to_cnfg.cpp)
configure_file(python_stuff.hpp            ${CONFIGED_SRC_DIR}/fileio/python_stuff.hpp COPYONLY)
configure_file(prepare_scratch_dir.py      ${CONFIGED_SRC_DIR}/scripts/prepare_scratch_dir.py COPYONLY)
configure_file(delete_scratch_dir.py       ${CONFIGED_SRC_DIR}/scripts/delete_scratch_dir.py COPYONLY)
configure_file(delete_scratch_files.py     ${CONFIGED_SRC_DIR}/scripts/delete_scratch_files.py COPYONLY)

# tell cmake to install the python script into the scripts subdirectory
install(FILES ${CONFIGED_SRC_DIR}/scripts/prepare_scratch_dir.py DESTINATION scripts)
install(FILES ${CONFIGED_SRC_DIR}/scripts/delete_scratch_dir.py DESTINATION scripts)
install(FILES ${CONFIGED_SRC_DIR}/scripts/delete_scratch_files.py DESTINATION scripts)

# get a list of all the header files
file(GLOB HEADER_FILES *.hpp)

# install the header files in include/sgchol_detail/fileio
foreach(HEADER_FILE ${HEADER_FILES})
  get_filename_component(HEADER_FILE_NAME ${HEADER_FILE} NAME)
  configure_file(${HEADER_FILE} ${SGCHOL_STAGE_INSTALL_DIR}/include/sgchol_detail/fileio/${HEADER_FILE_NAME} COPYONLY)
  install(FILES ${HEADER_FILE} DESTINATION include/sgchol_detail/fileio)
endforeach()