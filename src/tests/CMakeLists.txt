# Add a test of the blas library
add_executable(BLASTest_exe test_blas.cpp)
if (SGCHOL_BLAS_INTERFACE STREQUAL "internal")
  target_link_libraries(BLASTest_exe PRIVATE limited_blas)
elseif (SGCHOL_BLAS_INTERFACE STREQUAL "MKL")
  target_link_libraries(BLASTest_exe PRIVATE sgchol_mkl_interface)
  target_link_libraries(BLASTest_exe PRIVATE ${BLAS_LIBRARIES})
elseif (SGCHOL_BLAS_INTERFACE STREQUAL "Apple")
  target_link_libraries(BLASTest_exe PRIVATE sgchol_accelerate_interface)
  target_link_libraries(BLASTest_exe PRIVATE ${BLAS_LIBRARIES})
else()
  message(FATAL_ERROR "SGCHOL_BLAS_INTERFACE must be internal, MKL, or Apple")
endif()
add_test(NAME BLASTest
         COMMAND BLASTest_exe
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of file IO
add_executable(FileIOTest_exe test_fileio.cpp)
target_link_libraries(FileIOTest_exe PRIVATE sgchol)
add_test(NAME FileIOTest
         COMMAND FileIOTest_exe
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of mm5 functionality
add_executable(MM5Test_exe test_mm5.cpp)
target_link_libraries(MM5Test_exe PRIVATE sgchol)
add_test(NAME MM5Test
         COMMAND MM5Test_exe
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of smallest_to_end_with_sum_cap
add_executable(SmallToEnd_exe test_small_to_end.cpp)
target_link_libraries(SmallToEnd_exe PRIVATE sgchol)
add_test(NAME SmallToEnd
         COMMAND SmallToEnd_exe
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of the integral engine
add_executable(IntEngineTest_exe test_int_engine.cpp)
target_link_libraries(IntEngineTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(IntEngineTest_exe PRIVATE sgchol)
add_dependencies(IntEngineTest_exe test_integrals.txt.tar.bz2.DataExtractTarget)
add_test(NAME IntEngineTest
         COMMAND IntEngineTest_exe test_data_files/test_integrals.txt
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of libint
add_executable(LibintTest_exe test_libint.cpp)
target_link_libraries(LibintTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(LibintTest_exe PRIVATE sgchol)
add_dependencies(LibintTest_exe test_integrals.txt.tar.bz2.DataExtractTarget)
add_test(NAME LibintTest
         COMMAND LibintTest_exe test_data_files/test_integrals.txt
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of the utilities functions
add_executable(UtilitiesTest_exe test_utilities.cpp)
target_link_libraries(UtilitiesTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(UtilitiesTest_exe PRIVATE sgchol)
add_test(NAME UtilitiesTest
         COMMAND UtilitiesTest_exe
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of dense matrix Cholesky factorization
add_executable(DenseMatCholTest_exe test_dense_mat_chol.cpp)
target_link_libraries(DenseMatCholTest_exe PRIVATE sgchol)
add_test(NAME DenseMatCholTest
         COMMAND DenseMatCholTest_exe
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of the simple_chol function
add_executable(SimpleCholTest_exe test_simple_chol.cpp)
target_link_libraries(SimpleCholTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(SimpleCholTest_exe PRIVATE sgchol)
add_dependencies(SimpleCholTest_exe test_integrals.txt.tar.bz2.DataExtractTarget)
add_test(NAME SimpleCholTest
         COMMAND SimpleCholTest_exe test_data_files/test_integrals.txt
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of the batched_chol function
add_executable(BatchedCholTest_exe test_batched_chol.cpp)
target_link_libraries(BatchedCholTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(BatchedCholTest_exe PRIVATE sgchol)
add_dependencies(BatchedCholTest_exe test_integrals.txt.tar.bz2.DataExtractTarget)
add_test(NAME BatchedCholTest
         COMMAND BatchedCholTest_exe test_data_files/test_integrals.txt
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of the rhf density matrix tiling function
add_executable(RHFDMTilesTest_exe test_rhf_dm_tiles.cpp)
target_link_libraries(RHFDMTilesTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(RHFDMTilesTest_exe PRIVATE sgchol)
add_test(NAME RHFDMTilesTest
         COMMAND RHFDMTilesTest_exe ${CMAKE_SOURCE_DIR}/src/tests/test_rhf_dm_tiles_C.txt ${CMAKE_SOURCE_DIR}/src/tests/test_rhf_dm_tiles_DM.txt
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

# Add a test of the ERI vault, in which the OMP_NUM_THREADS environment variable is set to 4
add_executable(ERIVaultTest_exe test_eri_vault.cpp)
target_link_libraries(ERIVaultTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(ERIVaultTest_exe PRIVATE sgchol)
add_test(NAME ERIVaultTest
         COMMAND ERIVaultTest_exe
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(ERIVaultTest PROPERTIES ENVIRONMENT_MODIFICATION "OMP_NUM_THREADS=set:4")

# Add a test of the local JK build
add_executable(LocalJKTest_exe test_localJK.cpp)
target_link_libraries(LocalJKTest_exe PRIVATE ${OpenMP_CXX_LIBRARIES})
target_link_libraries(LocalJKTest_exe PRIVATE sgchol)
add_test(NAME LocalJKTest
         COMMAND LocalJKTest_exe ${CMAKE_SOURCE_DIR}/src/tests/test_localJK_formaldehyde_C.txt ${CMAKE_SOURCE_DIR}/src/tests/test_localJK_formaldehyde_J.txt ${CMAKE_SOURCE_DIR}/src/tests/test_localJK_formaldehyde_K.txt ${CMAKE_SOURCE_DIR}/src/tests/test_localJK_FHFH_C.txt ${CMAKE_SOURCE_DIR}/src/tests/test_localJK_FHFH_J.txt ${CMAKE_SOURCE_DIR}/src/tests/test_localJK_FHFH_K.txt
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(LocalJKTest PROPERTIES ENVIRONMENT_MODIFICATION "OMP_NUM_THREADS=set:4")

# Add a test of the python interface for the full 3 index cholesky tensor
configure_file(test_full_3index_cython.py ${SGCHOL_PYTHON_TEST_DIR}/test_full_3index_cython.py COPYONLY)
add_test(NAME CythonFull3IndexTest
         COMMAND ${Python3_EXECUTABLE} test_full_3index_cython.py
         WORKING_DIRECTORY ${SGCHOL_PYTHON_TEST_DIR})

# Add a test of uses of the tiled LJxj code
configure_file(test_tiled_LJxj_uses.py ${SGCHOL_PYTHON_TEST_DIR}/test_tiled_LJxj_uses.py COPYONLY)
add_test(NAME CythonTiledLJxjUsesTest
         COMMAND ${Python3_EXECUTABLE} test_tiled_LJxj_uses.py
         WORKING_DIRECTORY ${SGCHOL_PYTHON_TEST_DIR})
