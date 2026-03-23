import sgchol
import numpy as np

basis = "cc-pVDZ"
xyz = "O 0.0 0.0 0.0; H 0.9 0.0 0.0; H -0.1 0.9 0.0"
tol = 1.0e-7

c = sgchol.get_full_3index_cd(basis, xyz, tol)
print("\nFull 3-index cholesky tensor shape: ", c.shape)

tei = np.einsum('xpq,xrs->pqrs', c, c)

tei_check = np.zeros(4*[c.shape[1]])
with open("../test_data_files/test_integrals.txt", 'r') as f:
    read_integrals = False
    for line in f:
        if "Integral values" in line:
            read_integrals = True
            continue
        elif not read_integrals:
            continue
        words = line.split()
        if len(words) != 5:
            continue
        p = int(words[0])
        q = int(words[1])
        r = int(words[2])
        s = int(words[3])
        val = float(words[4])
        tei_check[p,q,r,s] = val
        tei_check[q,p,r,s] = val
        tei_check[p,q,s,r] = val
        tei_check[q,p,s,r] = val
        tei_check[r,s,p,q] = val
        tei_check[r,s,q,p] = val
        tei_check[s,r,p,q] = val
        tei_check[s,r,q,p] = val

bigdiff = np.max(np.abs(tei - tei_check))
if bigdiff > tol:
    raise ValueError("Error in 3-index transformation: biggest diff was %.2e" % bigdiff)

print("\nTest of full 3-index cholesky tensor passed!\n")
