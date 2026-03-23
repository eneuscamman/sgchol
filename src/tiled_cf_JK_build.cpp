#include <memory>
#include <iostream>
#include <cstdlib>
#include <string>
#include <exception>
#include <stdexcept>
#include <omp.h>
#include "tiled_cf.hpp"
#include "tiled_cf_JK_build.hpp"

namespace sgchol {

/**
 * @brief Use the sparse tiled Cholesky tensor to evaluate the Coulomb and exchange matrices.
 *
 * @param nao The number of atomic orbitals.
 * @param nocc The number of occupied orbitals.
 * @param mocoeff The occupied orbitals' MO coefficients in column-major format.  Each column is one MO.
 * @param Jmat A length nao*nao array that will hold the Coulomb matrix.
 * @param Kmat A length nao*nao array that will hold the exchange matrix.
 */
void sparse_tiled_coul_J_and_exch_K(const size_t nao, const size_t nocc, const std::vector<double> & mocoeff, double * Jmat, double * Kmat) {

    // Get a const reference to the stored LJxy tensor, also checking that the number of AOs matches the stored tensor.
    const TiledCholFacJJxxyy & LJxy = get_stored_LJxy(nao);
    
    // make sure the MO coefficient array size is correct
    if ( mocoeff.size() != nao * nocc ) {
        std::cerr << "error in sparse_tiled_coul_J_and_exch_K: mocoeff has the wrong size" << std::endl;
        throw std::runtime_error("error in sparse_tiled_coul_J_and_exch_K: mocoeff has the wrong size");
    }

    // Evaluate R^{J}_{x,j}.
    // This will also convert the MO coefficients to AO tile group order (TGO).
    std::vector<double> mocoeff_TGO(mocoeff.begin(), mocoeff.end());
    const TiledCholFacJJxxjj RJxj(LJxy, mocoeff_TGO);

    // evaluate J
    RJxj.evaluate_coulomb_matrix_J(nao, LJxy, mocoeff_TGO, Jmat);

    // evaluate K
    RJxj.evaluate_exchange_matrix_K(nao, Kmat);

    // symmetrize J and K
    #pragma omp parallel
    {

        auto symmetrize = [=](double * M) {
            for (size_t i = 0; i < nao; i++) {
                for (size_t j = 0; j < i; j++) {
                    double v = 0.5 * ( M[i + j * nao] + M[j + i * nao] );
                    M[i + j * nao] = v;
                    M[j + i * nao] = v;
                }
            }
        };

        #pragma omp sections
        {
            #pragma omp section
            symmetrize(Jmat);
            #pragma omp section
            symmetrize(Kmat);
        }

    }

}

} // end namespace sgchol
