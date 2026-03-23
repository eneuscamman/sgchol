# FILEPATH: <cmake/BLASSetup.cmake>

# This file contains cmake instructions to help
# find and organize the use of BLAS.

# If we are on macOS, we assume that apple's engineers know what they are doing
# and use the Accelerate framework for BLAS.
# Although there are parts of this code in which it is advangageous to manually
# call serialized BLAS routines, we do not try to optimize for this on macOS,
# as we are assuming that most macOS uses of this code will be on laptops
# for development purposes only.
#
# If we are not on macOS, we try to use both parallel and serial MKL.
# Some parts of the code can make good use of parallel MKL, where we let MKL
# split a large BLAS operation across multiple threads, but many parts of the code
# involve performing many small BLAS operations that may not have enough work
# to efficiently use multiple threads.  In these cases, we want to have the option
# of calling MKL's serial BLAS routines.
#
# If MKL cannot be set up, we fall back to using our internal generic BLAS,
# which is not optimized for any particular architecture and will likely be slow.

# If we are on macOS, we use Apple's Accelerate framework for BLAS.
if(APPLE)
  set(BLA_VENDOR "Apple")
  find_package(BLAS)
  if (BLAS_FOUND)
    message(STATUS "Linking against Apple's Accelerate framework")
    message(STATUS "BLAS libraries: ${BLAS_LIBRARIES}")
    #message(STATUS "BLAS linker flags: ${BLAS_LINKER_FLAGS}")
    set(SGCHOL_BLAS_INTERFACE "Apple")
    find_path(SGCHOL_MACOS_BLAS_HEADER_DIR Accelerate.h
              PATHS ${BLAS_LIBRARIES}/Headers
              NO_DEFAULT_PATH)
    if(NOT SGCHOL_MACOS_BLAS_HEADER_DIR)
      message(FATAL_ERROR "Accelerate.h not found")
    endif()
    message(STATUS "Accelerate header: ${SGCHOL_MACOS_BLAS_HEADER_DIR}")
  else()
    message(FATAL_ERROR "Failed to find Apple's Accelerate framework")
  endif()
endif()

# Otherwise, we try to find serial and threaded MKL with 64-bit integers
if (NOT BLAS_FOUND AND DEFINED ENV{MKLROOT})

  # check that we support the compiler for setting up MKL
  set(COMPILER_SUPPORTED_FOR_MKL_SETUP TRUE)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(STATUS "Detected C++ compiler: ${CMAKE_CXX_COMPILER_ID}")
    message(STATUS "Currently, only the GNU compiler is supported for setting up MKL")
    set(COMPILER_SUPPORTED_FOR_MKL_SETUP FALSE)
  endif()

  # find the MKL libraries that are needed
  if(COMPILER_SUPPORTED_FOR_MKL_SETUP)

    # save the default library suffixes
    set(MY_SAVED_CMAKE_FIND_LIBRARY_SUFFIXES ${CMAKE_FIND_LIBRARY_SUFFIXES})

    # get the lists of needed MKL libraries
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set(NEEDED_MKL_SHARED_LIBS "mkl_intel_ilp64" "mkl_gnu_thread" "mkl_core")
      set(NEEDED_MKL_STATIC_LIBS "mkl_intel_ilp64" "mkl_sequential" "mkl_core")
    else()
      message(FATAL_ERROR "Currently, only GNU compiler is supported for setting up MKL")
    endif()
    message(STATUS "Looking for the following MKL shared libraries: ${NEEDED_MKL_SHARED_LIBS}")
    message(STATUS "Looking for the following MKL static libraries: ${NEEDED_MKL_STATIC_LIBS}")

    # search for shared object versions of the MKL libraries we need
    set(CMAKE_FIND_LIBRARY_SUFFIXES ".so")
    set(SHARED_MKL_LIBS "")
    set(FOUND_ALL_MKL_LIBS TRUE)
    foreach(MKL_LIB_TO_FIND ${NEEDED_MKL_SHARED_LIBS})
      find_library(SHARED_MKL_LIB_THAT_WAS_FOUND_${MKL_LIB_TO_FIND}
                  ${MKL_LIB_TO_FIND}
                  PATHS $ENV{MKLROOT}/lib
                  NO_DEFAULT_PATH)
      if(NOT SHARED_MKL_LIB_THAT_WAS_FOUND_${MKL_LIB_TO_FIND})
        message(STATUS "Could not find shared version of this MKL library: ${MKL_LIB_TO_FIND}")
        set(FOUND_ALL_MKL_LIBS FALSE)
      else()
        list(APPEND SHARED_MKL_LIBS ${SHARED_MKL_LIB_THAT_WAS_FOUND_${MKL_LIB_TO_FIND}})
      endif()
    endforeach()

    # search for static versions of the MKL libraries we need
    set(CMAKE_FIND_LIBRARY_SUFFIXES ".a")
    set(STATIC_MKL_LIBS "")
    foreach(MKL_LIB_TO_FIND ${NEEDED_MKL_STATIC_LIBS})
      find_library(STATIC_MKL_LIB_THAT_WAS_FOUND_${MKL_LIB_TO_FIND}
                  ${MKL_LIB_TO_FIND}
                  PATHS $ENV{MKLROOT}/lib
                  NO_DEFAULT_PATH)
      if(NOT STATIC_MKL_LIB_THAT_WAS_FOUND_${MKL_LIB_TO_FIND})
        message(STATUS "Could not find static version of this MKL library: ${MKL_LIB_TO_FIND}")
        set(FOUND_ALL_MKL_LIBS FALSE)
      else()
        list(APPEND STATIC_MKL_LIBS ${STATIC_MKL_LIB_THAT_WAS_FOUND_${MKL_LIB_TO_FIND}})
      endif()
    endforeach()
    unset(MKL_LIB_TO_FIND)

    # restore the default library suffixes
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${MY_SAVED_CMAKE_FIND_LIBRARY_SUFFIXES})
    unset(MY_SAVED_CMAKE_FIND_LIBRARY_SUFFIXES)

  endif()

  # finish MKL setup if we found everything we need
  if (FOUND_ALL_MKL_LIBS AND COMPILER_SUPPORTED_FOR_MKL_SETUP)

    set(BLAS_FOUND TRUE)
    set(SGCHOL_BLAS_INTERFACE "MKL")
    
    # let the user know what we found
    message(STATUS "Found the MKL libraries we needed.")
    message(STATUS "Shared MKL libs: ${SHARED_MKL_LIBS}")
    message(STATUS "Static MKL libs: ${STATIC_MKL_LIBS}")

    # make sure all the shared MKL libs are in the same directory
    set(MKL_SHARED_LIB_DIR "")
    foreach(MKL_LIB_WE_FOUND ${SHARED_MKL_LIBS})
      if(MKL_SHARED_LIB_DIR)
        get_filename_component(CURRENT_MKL_LIB_DIR ${MKL_LIB_WE_FOUND} DIRECTORY)
        if(NOT MKL_SHARED_LIB_DIR STREQUAL CURRENT_MKL_LIB_DIR)
          message(STATUS "Found shared MKL libraries in different directories:")
          message(STATUS "  ${MKL_SHARED_LIBS}")
          message(FATAL_ERROR "All shared MKL libraries must be in the same directory")
        endif()
        unset(CURRENT_MKL_LIB_DIR)
      else()
        unset(MKL_SHARED_LIB_DIR)
        get_filename_component(MKL_SHARED_LIB_DIR ${MKL_LIB_WE_FOUND} DIRECTORY)
      endif()
    endforeach()
    unset(MKL_LIB_WE_FOUND)

    # set up compiling and linking arguments for MKL
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      
      # set the MKL link flags for shared libraries
      set(SHARED_MKL_LINK_FLAGS "-m64 -L${MKL_SHARED_LIB_DIR} -Wl,--no-as-needed")
      #string append the needed MKL libraries to the link flags in -lname format
      foreach(MKL_SHARED_LIB_NEEDED ${NEEDED_MKL_SHARED_LIBS})
        string(APPEND SHARED_MKL_LINK_FLAGS " -l${MKL_SHARED_LIB_NEEDED}")
      endforeach()
      unset(MKL_SHARED_LIB_NEEDED)
      string(APPEND SHARED_MKL_LINK_FLAGS " -lgomp -lpthread -lm -ldl")

      # set the MKL link flags for static libraries
      set(STATIC_MKL_LINK_FLAGS "-Wl,--exclude-libs,ALL -m64 -Wl,--start-group")
      foreach(MKL_STATIC_LIB ${STATIC_MKL_LIBS})
        string(APPEND STATIC_MKL_LINK_FLAGS " ${MKL_STATIC_LIB}")
      endforeach()
      unset(MKL_STATIC_LIB)
      string(APPEND STATIC_MKL_LINK_FLAGS " -Wl,--end-group -lpthread -lm -ldl")

      # set the MKL compile flags
      set(MKL_COMP_FLAGS "-DMKL_ILP64 -m64 -I$ENV{MKLROOT}/include")

    else()
      message(FATAL_ERROR "Currently, only GNU compiler is supported for setting up MKL")
    endif()

    message(STATUS "Shared MKL link flags: ${SHARED_MKL_LINK_FLAGS}")
    message(STATUS "Static MKL link flags: ${STATIC_MKL_LINK_FLAGS}")
    message(STATUS "MKL compile flags: ${MKL_COMP_FLAGS}")

  # otherwise, let the user know
  else()
    message(STATUS "Unable to set up MKL.  Will try to find another BLAS implementation.")
  endif()

  # unset some no-longer-needed variables
  unset(SHARED_MKL_LIBS)
  unset(STATIC_MKL_LIBS)

endif()

# Otherwise, we use our own internal generic BLAS
# and print a warning message about efficiency.
if (NOT BLAS_FOUND)
  set(SGCHOL_BLAS_INTERFACE "internal")
  message(WARNING "External BLAS not found.  Using internal BLAS.  Efficiency will be poor.")
endif()
