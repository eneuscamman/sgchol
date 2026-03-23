import os
import sys

# set the directory name to use for sgchol's scratch
sgchol_scratch = '.sgchol_scratch'

# get a list of the files in the current directory
fnames = os.listdir()

# if the scratch directory does not exist, we have a problem
if sgchol_scratch not in fnames:
    print('python could not find the scratch directory "%s" to delete. Exiting...' % sgchol_scratch, flush=True)
    sys.exit(1)

# if the scratch directory name is a file that is not a directory, we have a problem
if not os.path.isdir(sgchol_scratch):
    print('python saw that "%s" is not a directory and so will not delete it. Exiting...' % sgchol_scratch, flush=True)
    sys.exit(1)

# remove all files in the scratch directory that end with ".sgchol_data"
fnames = os.listdir(sgchol_scratch)
for fname in fnames:
    if fname.endswith('.sgchol_data'):
        to_delete = os.path.join(sgchol_scratch, fname)
        try:
            os.remove(to_delete)
        except:
            print('python failed to remove the file "%s"' % to_delete, flush=True)
            sys.exit(1)

# remove the scratch directory
try:
    os.rmdir(sgchol_scratch)
except:
    print('python failed to remove the scratch directory "%s".  It may not be empty.' % sgchol_scratch, flush=True)
    fnames = os.listdir(sgchol_scratch)
    if len(fnames) > 0:
        print('python found the following files in the scratch directory:\n')
        for fname in fnames:
            print('  %s' % fname)
        print('', flush=True)
    sys.exit(1)

# return a successful exit code
sys.exit(0)
