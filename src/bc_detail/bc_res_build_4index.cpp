#include <iostream>
#include <iomanip>
#include "../batched_cholesky.hpp"

namespace sgchol {

/**
 * @brief Uses the Cholesky factorization to build the dense 4-index ERIs.
 *
 * @param eris On exit, the nao x nao x nao x nao dense ERI array.
 */
void BatchedResult::build_dense_4index_eris(std::vector<double> & eris) const {

    const size_t m = nao; // number of atomic orbitals
    eris.assign(m*m*m*m, 0.0);
    for (size_t pq = 0; pq < nsig_aop; pq++) {
        const size_t p = pvals->at(pq);
        const size_t q = qvals->at(pq);
        for (size_t rs = pq; rs < nsig_aop; rs++) {
            const size_t r = pvals->at(rs);
            const size_t s = qvals->at(rs);
            double val = 0.0;
            for (size_t k = 0; k < nfactor; k++) {
                val += L->at(pq + k * nsig_aop) * L->at(rs + k * nsig_aop);
            }
            eris.at(p + m*q + m*m*r + m*m*m*s) = val;
            eris.at(q + m*p + m*m*r + m*m*m*s) = val;
            eris.at(p + m*q + m*m*s + m*m*m*r) = val;
            eris.at(q + m*p + m*m*s + m*m*m*r) = val;
            if ( rs != pq ) {
                eris.at(r + m*s + m*m*p + m*m*m*q) = val;
                eris.at(s + m*r + m*m*p + m*m*m*q) = val;
                eris.at(r + m*s + m*m*q + m*m*m*p) = val;
                eris.at(s + m*r + m*m*q + m*m*m*p) = val;
            }
        }
    }

}

} // end namespace sgchol