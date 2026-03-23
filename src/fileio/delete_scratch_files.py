import os
import sys

# set the directory name to use for sgchol's scratch
sgchol_scratch = '.sgchol_scratch'

# Get the files in the scratch directory to delete.
# This is a : separated list of file names passed in as the first command line argument.
files_to_delete = sys.argv[1].split(':')

# get a list of the files in the current directory
fnames = os.listdir()

# if the scratch directory does not exist, we have a problem
if sgchol_scratch not in fnames:
    print('python could not find the scratch directory "%s" to delete files from. Exiting...' % sgchol_scratch, flush=True)
    sys.exit(1)

# if the scratch directory name is a file that is not a directory, we have a problem
if not os.path.isdir(sgchol_scratch):
    print('python saw that "%s" is not a directory and so will not delete files from within it. Exiting...' % sgchol_scratch, flush=True)
    sys.exit(1)

# remove the requested files (but only files that end with the .sgchol_data suffix)
for fname in files_to_delete:
    if len(fname) == 0:
        continue
    if not fname.endswith('.sgchol_data'):
        print('python saw that "%s" does not end with ".sgchol_data" and so will not delete it. Exiting...' % fname, flush=True)
        sys.exit(1)
    else:
        to_delete = os.path.join(sgchol_scratch, fname)
        if not os.path.isfile(to_delete):
            print('python could not find the scratch file "%s" to remove' % to_delete, flush=True)
            sys.exit(1)
        try:
            os.remove(to_delete)
        except:
            print('python failed to remove the file "%s"' % to_delete, flush=True)
            sys.exit(1)

# return a successful exit code
sys.exit(0)
