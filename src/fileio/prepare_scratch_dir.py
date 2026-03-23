import os
import sys

# set the directory name to use for sgchol's scratch
sgchol_scratch = '.sgchol_scratch'

# get a list of the files in the current directory
fnames = os.listdir()

# if the scratch directory name is a file that is not a directory, we have a problem
if sgchol_scratch in fnames:
    if not os.path.isdir(sgchol_scratch):
        print('python saw that the file "%s" exists but is not a directory. Exiting...' % sgchol_scratch, flush=True)
        sys.exit(1)

# if the scratch directory does not exist, create it
else:
    os.mkdir(sgchol_scratch)

# return a successful exit code
sys.exit(0)
