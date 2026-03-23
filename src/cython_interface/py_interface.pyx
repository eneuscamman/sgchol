# distutils: language=c++

from libcpp cimport bool as cpp_bool
from libcpp.string cimport string
from libcpp.vector cimport vector
from cython.view cimport array as cvarray
import numpy as np

cdef extern void cysgchol_prep_bc_for_full_3index(const string & basis,
                                                  const string & xyz,
                                                  const double tol,
                                                  size_t & nao,
                                                  size_t & nfac,
                                                  size_t & nsig_aop)

cdef extern void cysgchol_fill_full_3index(const size_t nao,
                                           const size_t nfac,
                                           const size_t nsig_aop,
                                           double * const full3index)

cdef extern size_t cysgchol_prepare_LJxy(const string & basis,
                                         const string & xyz,
                                         const double tol,
                                         const int use_disk)

cdef extern void cysgchol_free_LJxy()

cdef extern void cysgchol_build_J_and_K(const size_t nao,
                                        const size_t nocc,
                                        const vector[double] & mocoeff,
                                        double * Jmat,
                                        double * Kmat)

cdef extern void cysgchol_build_J_and_K_local(const string & xyz,
                                              const string & basis,
                                              const size_t nao,
                                              const size_t nocc,
                                              const double tol,
                                              const vector[double] & mocoeff,
                                              double * Jmat,
                                              double * Kmat,
                                              const cpp_bool verbose)

cdef extern void cysgchol_tiled_ao2mo_loc_and_o1(const size_t nao,
                                                 const string & lc_str,
                                                 const string & all_chars,
                                                 const double * moc_start_stop,
                                                 const double * all_moc,
                                                 const string & all_tei_requests,
                                                 const vector[double *] & output_arrays)

cdef extern void cysgchol_clear_eri_vault()


def get_full_3index_cd(basis, xyz, double tol):
  """
  Calculate the full 3-index Cholesky tensor for the electron repulsion integrals.

  This function takes the basis set, atomic coordinates, and a tolerance value as input
  and calculates the full 3-index Cholesky tensor for the electron repulsion integrals.

  Parameters:
      basis (string): The basis set to use.
        xyz (string): Atomic coordinates in Angstroms in pyscf format.
        tol  (float): Tolerance value for the Cholesky decomposition.

  Returns:
      The full 3-index Cholesky tensor, shape (n_cholesky_factor, nao, nao).
  """
  
  # convert to c++ strings
  cdef string sbasis = basis.encode('utf-8')
  cdef string sxyz = xyz.encode('utf-8')
  
  # perform the batched cholesky and put key results on disk
  cdef size_t nao = 0
  cdef size_t nfac = 0
  cdef size_t nsig_aop = 0
  cysgchol_prep_bc_for_full_3index(sbasis, sxyz, tol, nao, nfac, nsig_aop)

  # prepare output tensor and return it if it is trivial
  retval = np.ascontiguousarray( np.zeros([nfac, nao, nao]) )
  if nao == 0 or nfac == 0:
    return retval
  
  # read data off of disk and fill the output tensor
  cdef double [:, :, :] retval_view = retval
  cdef double * retval_ptr = &retval_view[0,0,0]
  cysgchol_fill_full_3index(nao, nfac, nsig_aop, retval_ptr)
  
  # return the full 3-index Cholesky tensor
  return retval


def prepare_LJxy(basis, xyz, double tol, int use_disk=1):
  """
  Calculates and makes ready the sparsely tiled L^{J}_{x,y} Cholesky factor tensor.

  This function should be called before attempting to perform any Cholesky-based
  Fock builds or AO-to-MO two-electron integral transformations.
  When the L^{J}_{x,y} tensor is no longer needed, remember to call the
  free_LJxy function to free up the memory used by the sparse tiled storage.

  Parameters:
      basis (string): The basis set to use.
        xyz (string): Atomic coordinates in Angstroms in pyscf format.
        tol  (float): Tolerance value for the Cholesky decomposition.
   use_disk    (int): If 0, saved ERIs will be stored in memory, otherwise they will be disked.

  Returns:
      The number of atomic orbitals.
  """

  # convert to c++ strings
  cdef string sbasis = basis.encode('utf-8')
  cdef string sxyz = xyz.encode('utf-8')

  # evaluate the L^{J}_{x,y} tensor (it will be retained in internal storage)
  return cysgchol_prepare_LJxy(sbasis, sxyz, tol, use_disk)
  

def free_LJxy():
  """
  Deallocates the internally-stored sparsely tiled L^{J}_{x,y} Cholesky factor tensor.
  """

  # deallocate L^{J}_{x,y}
  cysgchol_free_LJxy()
  
def build_J_and_K(double [:, :] mocoeff not None):
  """
  Evaluates the Coulomb and exchange matrices

  This function uses the stored L^{J}_{x,y} tensor to evaluate
  the Coulomb "J" and exchange "K" matrices.

  Parameters:
      mocoeff (array): Numpy array that holds the occupied MOs' LCAO coefficients.
                       mocoeff[:,i] holds the MO coefficients for the ith occupied MO.
  Returns:
      The Coulomb "J" and exchange "K" matrices.
  """

  # get the number of atomic orbitals
  cdef size_t nao = mocoeff.shape[0]

  # get the number of occupied orbitals
  cdef size_t nocc = mocoeff.shape[1]

  # copy the MO coefficients into a vector
  cdef vector[double] movec
  cdef size_t p, i
  movec.resize(nao*nocc)
  for i in range(nocc):
    for p in range(nao):
      movec[p + nao*i] = mocoeff[p,i]

  # allocate J and K
  J = np.ascontiguousarray( np.zeros([nao, nao]) )
  K = np.ascontiguousarray( np.zeros([nao, nao]) )

  # return now if nocc or nao is zero
  if nocc == 0 or nao == 0:
    return J, K

  # get views of J and K
  cdef double [:,:] J_view = J
  cdef double [:,:] K_view = K

  # get pointers to J and K data
  cdef double * J_ptr = &J_view[0,0]
  cdef double * K_ptr = &K_view[0,0]

  # evaluate J and K
  cysgchol_build_J_and_K(nao, nocc, movec, J_ptr, K_ptr)

  # return the J and K matrices
  return J, K


def clear_eri_vault():
  """Clears the ERI vault storage (which is used by the local J and K build)"""
  cysgchol_clear_eri_vault()


def build_J_and_K_local(xyz, basis, double [:, :] mocoeff not None, double tol, cpp_bool verbose):
  """
  Evaluates the Coulomb and exchange matrices using the local JK algorithm

  This function attempts to use sparsity in the density matrix to quickly build
  the Coulomb "J" and exchange "K" matrices.

  Parameters:
         xyz (string): A PySCF-style XYZ string for the system in Angstroms.
       basis (string): The AO basis set to use.
      mocoeff (array): Numpy array that holds the occupied MOs' LCAO coefficients.
                       mocoeff[:,i] holds the MO coefficients for the ith occupied MO.
         tol (double): Accuracy tolerance for the matrix elements of J and K.
       verbose (bool): Whether to print verbosely.
  Returns:
      The Coulomb "J" and exchange "K" matrices.
  """

  # get the number of atomic orbitals
  cdef size_t nao = mocoeff.shape[0]

  # get the number of occupied orbitals
  cdef size_t nocc = mocoeff.shape[1]

  # copy the MO coefficients into a vector
  cdef vector[double] movec
  cdef size_t p, i
  movec.resize(nao*nocc)
  for i in range(nocc):
    for p in range(nao):
      movec[p + nao*i] = mocoeff[p,i]

  # allocate J and K
  J = np.ascontiguousarray( np.zeros([nao, nao]) )
  K = np.ascontiguousarray( np.zeros([nao, nao]) )

  # return now if nocc or nao is zero
  if nocc == 0 or nao == 0:
    return J, K

  # get views of J and K
  cdef double [:,:] J_view = J
  cdef double [:,:] K_view = K

  # get pointers to J and K data
  cdef double * J_ptr = &J_view[0,0]
  cdef double * K_ptr = &K_view[0,0]

  # convert to c++ strings
  cdef string sbasis = basis.encode('utf-8')
  cdef string sxyz = xyz.encode('utf-8')

  # evaluate J and K
  cysgchol_build_J_and_K_local(sxyz, sbasis, nao, nocc, tol, movec, J_ptr, K_ptr, verbose)

  # return the J and K matrices
  return J, K


def ao2mo_loc_and_o1(codes, mocoeff_dict, lc):
  """
  Performs AO to MO two-electron intetral transforms.

  Parameters:
      codes:        A list of 4-character strings.  Each code requests one integral transform,
                    with the 4 characters specifying which MO coefficients to use for each index.
      mocoeff_dict: A dictionary that maps 1-character strings to the numpy arrays holding 
                    the corresponding MO coefficients.
      lc:           The character code that indicates localized orbitals.
  Returns:
      A list of 4-index numpy arrays, each holding the MO integrals for its code.
  """

  if len(mocoeff_dict) < 1:
    raise RuntimeError("There should be at least one set of MOs")
  if len(codes) < 1:
    raise RuntimeError("There should be at least one input code")

  # Get the total number of MO coefficients we received.
  # Also set the number of AOs and make sure it is the same for all the MO coefficient matrices.
  n_total_mo_coeff = 0
  nao = -1
  for x in mocoeff_dict:
    n_total_mo_coeff += mocoeff_dict[x].size
    if len(mocoeff_dict[x].shape) != 2:
      raise RuntimeError("all sets of MO coefficients should be given as 2D numpy arrays")
    if nao < 0:
      nao = mocoeff_dict[x].shape[0]
    if nao != mocoeff_dict[x].shape[0]:
      raise RuntimeError("all sets of MO coefficients must have the same number of AOs")

  # Prepare:
  #   1. A string holding all the code characters.
  #   2. A corresponding array telling the starts and stops of the MO coefficients.
  #   3. One long array holding all the MO coefficients.
  all_chars = ""
  moc_start_stop = np.zeros([ len(mocoeff_dict) + 1 ])
  all_moc = np.zeros([n_total_mo_coeff])
  moc_start = 0
  i = 0
  for x in mocoeff_dict:
    all_chars = all_chars + x
    moc_start_stop[i] = moc_start + 0.1
    moc_end = moc_start + mocoeff_dict[x].size
    all_moc[moc_start:moc_end] = np.reshape(np.transpose(mocoeff_dict[x]), [-1])
    moc_start = moc_end
    i += 1
  moc_start_stop[i] = moc_start + 0.1

  # Prepare one long string that concatenates all the 4-character strings.
  # Also prepare output arrays and get pointers to their data.
  all_codes = ""
  outputs = []
  cdef vector[double *] out_ptrs
  out_ptrs.resize(len(codes))
  cdef double [:,:,:,:] out_view
  for i, code in enumerate(codes):
    if len(code) != 4:
      raise RuntimeError("all codes must be 4 characters long")
    all_codes = all_codes + code
    outputs.append( np.zeros([ mocoeff_dict[code[j]].shape[1] for j in range(len(code)) ], order='F') )
    #print("created output array of size %i" % outputs[-1].size, flush=True)
    out_view = outputs[-1]
    out_ptrs[i] = &out_view[0,0,0,0]

  # get array views and corresponding pointers for the starts and stops and the array of all MO coefficients
  cdef double [:] moc_start_stop_view = moc_start_stop
  cdef double * moc_start_stop_ptr = &moc_start_stop_view[0]
  cdef double [:] all_moc_view = all_moc
  cdef double * all_moc_ptr = &all_moc_view[0]

  # perform the integral transformations and return the result
  cysgchol_tiled_ao2mo_loc_and_o1(nao, lc.encode('utf-8'), all_chars.encode('utf-8'), moc_start_stop_ptr, all_moc_ptr, all_codes.encode('utf-8'), out_ptrs)
  return outputs
