# get a list of all the header files
file(GLOB HEADER_FILES *.hpp)

# install the header files in include/sgchol_detail/local_jk
foreach(HEADER_FILE ${HEADER_FILES})
  get_filename_component(HEADER_FILE_NAME ${HEADER_FILE} NAME)
  configure_file(${HEADER_FILE} ${SGCHOL_STAGE_INSTALL_DIR}/include/sgchol_detail/local_jk/${HEADER_FILE_NAME} COPYONLY)
  install(FILES ${HEADER_FILE} DESTINATION include/sgchol_detail/local_jk)
endforeach()