import time
import sgchol
import numpy as np

basis = "cc-pVDZ"
xyz = "O  0.0  0.0  0.0; H  1.0  0.0  0.0; H -0.1  1.0  0.0; H -5.0  0.5  0.5; H -5.0  1.1  0.7"
tol = 1.0e-6

print("")
print("#################################################")
print("## First we test J and K builds via tiled LJxy ##")
print("#################################################")
print("", flush=True)

# load the local MO coefficients
local_mo_coeff = np.loadtxt("../test_data_files/H2O_H2_Cmat.txt")

# prepare the cholesky 3-index tensor in tiled form
sgchol.prepare_LJxy(basis, xyz, tol)

# build the J and K matrices
start_time = time.time()
J_ao, K_ao = sgchol.build_J_and_K(local_mo_coeff)
print(f"\nTime to build J and K matrices: {time.time() - start_time:.6f} seconds", flush=True)

# load the correct J and K matrices that we will compare against
correct_Jmat = np.loadtxt("../test_data_files/H2O_H2_Jmat.txt")
correct_Kmat = np.loadtxt("../test_data_files/H2O_H2_Kmat.txt")

# evaluate, print, and check the errors
maxJerror = np.amax(np.abs(J_ao - correct_Jmat))
maxKerror = np.amax(np.abs(K_ao - correct_Kmat))
print(f"\nMax error in J matrix: {maxJerror:.2e}")
print(  f"Max error in K matrix: {maxKerror:.2e}\n", flush=True)
if maxJerror > tol:
    raise ValueError(f"J matrix error above the {tol:.2e} tolerance threshold.")
if maxKerror > tol:
    raise ValueError(f"K matrix error above the {tol:.2e} tolerance threshold.")

print("")
print("###################################################")
print("## Test of J and K builds via tiled LJxy passed! ##")
print("###################################################")
print("")

print("")
print("#####################################################")
print("## Next we test tiled ao2mo for local and O(1) MOs ##")
print("#####################################################")
print("", flush=True)

# construct some made up MO coefficients
np.random.seed(723904)
made_up_mocoeff = np.random.rand(J_ao.shape[0], 7)

# create the MO coefficient dictionary
moc_dict = { "L": local_mo_coeff, "M": made_up_mocoeff, "m": 1.0 * made_up_mocoeff[:, 1:3], "t": 1.0 * made_up_mocoeff[:, 4:7],
             "z": 1.0 * local_mo_coeff[:, :2] }

# create a list of codes specifying which TEI slices to compute
codes = ["zLzL", "MLLt", "mtLM", "LMMt", "tMmt", "MmtL"]

# perform the AO to MO integral transforms
TEI_slices = sgchol.ao2mo_loc_and_o1(codes, moc_dict, "L")

# deallocate the cholesky 3-index tensor
sgchol.free_LJxy()

# combine the made up coefficients with the localized MO coefficients to create an overall set of MO coefficients
C = np.concatenate([local_mo_coeff, made_up_mocoeff], axis=1)

# get the full set of TEIs in this MO basis to compare against
full3i_ao = sgchol.get_full_3index_cd(basis, xyz, tol)
full3i_mo = np.einsum('xpq,pi,qj->xij', full3i_ao, C, C, optimize=True)
tei_mo = np.einsum('xij,xkl->ijkl', full3i_mo, full3i_mo, optimize=True)

## compute and print LJzL for comparison
#LJzL = np.einsum('xpq,pi,qj->xij', full3i_ao, moc_dict["z"], moc_dict["L"], optimize=True)
#print("\nPrint LJzL for comparison:")
#for J in range(LJzL.shape[0]):
#    for b in range(LJzL.shape[1]):
#        for j in range(LJzL.shape[2]):
#            print(f"J = {J}, b = {b}, j = {j}, LJbj = {LJzL[J, b, j]:.15e}")
#print("", flush=True)

# get starts and stops for the slices to help with comparison
slice_sta = {"M": local_mo_coeff.shape[1], "L": 0, "z": 0}
slice_sta['m'] = slice_sta['M'] + 1
slice_sta['t'] = slice_sta['M'] + 4
slice_sto = {"M": C.shape[1], "L": local_mo_coeff.shape[1], "z": 2}
slice_sto['m'] = slice_sta['m'] + 2
slice_sto['t'] = slice_sta['t'] + 3

# compare the slices
print("")
for i in range(len(codes)):
    code = codes[i]
    max_diff = np.amax( np.abs( TEI_slices[i] - tei_mo[slice_sta[code[0]]:slice_sto[code[0]],
                                                       slice_sta[code[1]]:slice_sto[code[1]],
                                                       slice_sta[code[2]]:slice_sto[code[2]],
                                                       slice_sta[code[3]]:slice_sto[code[3]]] ) )
    print(f"Max difference in slice {code}: {max_diff:.2e}", flush=True)
    if max_diff > tol:
        print("\nSomething is wrong. Comparing in detail:\n")
        for a in range(slice_sta[code[0]], slice_sto[code[0]]):
            aa = a - slice_sta[code[0]]
            for b in range(slice_sta[code[1]], slice_sto[code[1]]):
                bb = b - slice_sta[code[1]]
                for c in range(slice_sta[code[2]], slice_sto[code[2]]):
                    cc = c - slice_sta[code[2]]
                    for d in range(slice_sta[code[3]], slice_sto[code[3]]):
                        dd = d - slice_sta[code[3]]
                        print("(%4i %4i | %4i %4i):  val = %14.6e   ref = %14.6e"
                                  % (a, b, c, d, TEI_slices[i][aa, bb, cc, dd], tei_mo[a, b, c, d]))
        print("", flush=True)
        raise ValueError(f"Max difference was above the tolerance of {tol:.2e} in slice {code}.")

print("")
print("########################################################")
print("## Test of tiled ao2mo for local and O(1) MOs passed! ##")
print("########################################################")
print("", flush=True)
