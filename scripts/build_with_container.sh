#!/bin/bash

# save the input arguments to this script and then use "set --" to clear them
build_sgchol_saved_args=("$@")
if [ $# -ne 1 ]; then
  echo "ERROR: build script expects to get install path as a command line argument"
  exit 1
fi
export SGCHOL_INSTALL_PATH=$1 #first argument is the path to where we want to install sgchol
set --

# set up environment (python virtual environment, pyscf, MKL, etc.)
. /opt/mysoftware/misc/env_setup.sh

export CMAKE_PREFIX_PATH="/opt/mysoftware/eigen/install:/opt/mysoftware/boost/install:/opt/mysoftware/libint/install:/opt/intel/oneapi/mkl/latest"
export LIBINT_ROOT=/opt/mysoftware/libint/install

# configure
cmake .. -DCMAKE_INSTALL_PREFIX=$SGCHOL_INSTALL_PATH
# -D Python_EXECUTABLE=/opt/local/bin/python3.8
if [ "$?" -ne 0 ]; then
  echo "stopping after failure when running cmake"
  exit 1
fi

# now compile
make -j4
if [ "$?" -ne 0 ]; then
  echo "stopping after failure when compiling"
  exit 1
fi

# now do tests
echo ""
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo ""
make test
if [ "$?" -ne 0 ]; then
  echo "stopping after failed test"
  exit 1
fi

# now install
make install

