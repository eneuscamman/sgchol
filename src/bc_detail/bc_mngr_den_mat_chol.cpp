#include <iostream>
#include <iomanip>
#include <cmath>
#include <omp.h>
#include "bc_manager.hpp"
#include "../dense_mat_chol.hpp"
#include "../timers.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::dense_matrix_cholesky() {

    PrintOnDestructTimer dmc_timer("dense matrix cholesky");

    dmc_timer.toggle();

    // get a reference to the pivot block
    std::vector<double> & pivot_block = *storage_for_L;

    // Perform dense cholesky factorization of the pivot block
    // with a lower tolerance to encourage all pivots to be used.
    // This reorders the rows and columns.
    n_piv_used = sgchol::dense_matrix_cholesky(n_total_pivots, pivot_block,
                                               pbci_new_to_old, largest_in_col, 1.0e-15 * tol, true);
    if ( n_piv_used != n_total_pivots ) {
        std::cerr << "Error in batched cholesky: dense_matrix_cholesky failed to use all pivots" << std::endl;
        throw std::runtime_error("Error in batched cholesky: dense_matrix_cholesky failed to use all pivots");
    }

    // ensure that the largest in column values work as expected
    for (size_t j = 0; j < n_total_pivots; j++) {
        for (size_t i = 0; i < n_total_pivots; i++) {
            if ( std::abs( pivot_block.at(i + j * n_total_pivots) ) > largest_in_col.at(j) ) {
                std::cerr << "Error: col " << j << " of pivot_block had incorrect largest-in-col value" << std::endl;
                throw std::runtime_error("Error: bad largest-in-col value in pivot_block");
            }
        }
        if ( j > 0 && largest_in_col.at(j) > 1.000000001 * largest_in_col.at(j-1) ) {
            std::cerr << "largest_in_col.at(" << j   << ") = " << largest_in_col.at(j)   << std::endl;
            std::cerr << "largest_in_col.at(" << j-1 << ") = " << largest_in_col.at(j-1) << std::endl;
            std::cerr << "Error in batched cholesky: largest_in_col not in descending order" << std::endl;
            throw std::runtime_error("Error in batched cholesky: largest_in_col not in descending order");
        }
    }

    if (verbose) {
        std::cout << "\nDense Cholesky factorization complete." << std::endl
                  << "   matrix dimension: " << std::setw(6) << n_total_pivots << std::endl
                  << "   pivots used:      " << std::setw(6) << n_piv_used << std::endl;
    }

}

} // end namespace sgchol