
# Find all the .c files
file(GLOB LIMITED_BLAS_SOURCE_FILES *.c)

# Add the cpp interface file
list(APPEND LIMITED_BLAS_SOURCE_FILES limited_blas.cpp)

# Build the library
add_library(limited_blas STATIC ${LIMITED_BLAS_SOURCE_FILES})
set_target_properties(limited_blas PROPERTIES INCLUDE_DIRECTORIES "")
