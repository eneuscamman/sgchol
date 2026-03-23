
# Build the library
add_library(sgchol_accelerate_interface STATIC interface.cpp)
target_include_directories(sgchol_accelerate_interface PRIVATE ${SGCHOL_MACOS_BLAS_HEADER_DIR})
target_compile_definitions(sgchol_accelerate_interface PRIVATE
       ACCELERATE_NEW_LAPACK
       ACCELERATE_LAPACK_ILP64
 )
