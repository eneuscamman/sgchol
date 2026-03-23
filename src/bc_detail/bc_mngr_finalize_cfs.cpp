#include <iostream>
#include <iomanip>
#include <omp.h>
#include "bc_manager.hpp"
#include "../blas_interface.hpp"
#include "../timers.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::finalize_cholesky_factors() {

    PrintOnDestructTimer timer("cholesky in below-pivot block");

    timer.toggle();

    // get a reference to the final cholesky factor storage
    std::vector<double> & final_chol_block = *storage_for_L;

    // set the minimum number of multipy-adds needed to switch to parallel dgemm
    const size_t min_multadds_for_gemm    = 128 * 128 * 8;

    // Now we repeat the Cholesky factorization process that was used in
    // the pivot block for the below-pivot rows of the Cholesky factor matrix.

    // non BLAS version using loops (we keep it here for reference)
    //for (size_t j = 0; j < n_piv_used; j++) {
    //
    //    // scale by diagonal sqrt
    //    for (size_t i = n_total_pivots; i < n_final_rows; i++) {
    //        final_chol_block.at(i + j * n_final_rows) /= largest_in_col.at(j);
    //    }
    //
    //    // Subtract this factor's effect from the rest of the columns.
    //    for (size_t k = j + 1; k < n_piv_used; k++) {
    //        const double kval = final_chol_block.at(k + j * n_final_rows);
    //        for (size_t i = n_total_pivots; i < n_final_rows; i++) {
    //            final_chol_block.at(i + k * n_final_rows) -= final_chol_block.at(i + j * n_final_rows) * kval;
    //        }
    //    }
    //
    //}

    // BLAS version
    const size_t chunk_width_suggestion = 64;
    const size_t n_lower_rows = n_final_rows - n_total_pivots;
    size_t cols_done = 0;
    while ( cols_done < n_piv_used ) {
        const size_t chunk_start = cols_done;
        const size_t chunk_end = std::min(n_piv_used, chunk_start + chunk_width_suggestion);
        const size_t chunk_width = chunk_end - chunk_start;
        for (size_t j = chunk_start; j < chunk_end; j++) {
            const double scale = 1.0 / largest_in_col.at(j);
            double * active_col = final_chol_block.data() + n_total_pivots + j * n_final_rows;
            sgchol::blas::dscal(n_lower_rows, scale, active_col, 1);
            if ( j + 1 == chunk_end )
                break;
            //for (size_t k = j + 1; k < chunk_end; k++) {
            //    for (size_t i = n_total_pivots; i < n_final_rows; i++) {
            //        final_chol_block.at(i + k * n_final_rows) -=   final_chol_block.at(i + j * n_final_rows)
            //                                                     * final_chol_block.at(k + j * n_final_rows);
            //    }
            //}
            const size_t m = n_lower_rows;
            const size_t n = chunk_end - j - 1;
            const size_t k = 1;
            if ( m * n * k >= min_multadds_for_gemm )
                sgchol::blas::dgemm('N', 'T', m, n, k,
                                    -1.0, active_col, n_final_rows,
                                          active_col - n_total_pivots + j + 1, n_final_rows,
                                     1.0, active_col + n_final_rows, n_final_rows);
            else
                sgchol::blas::ser::dgemm('N', 'T', m, n, k,
                                        -1.0, active_col, n_final_rows,
                                              active_col - n_total_pivots + j + 1, n_final_rows,
                                         1.0, active_col + n_final_rows, n_final_rows);
        }
        if ( chunk_end != n_piv_used ) {
            //for (size_t k = chunk_start; k < chunk_end; k++) {
            //    for (size_t j = chunk_end; j < n_piv_used; j++) {
            //        for (size_t i = n_total_pivots; i < n_final_rows; i++) {
            //            final_chol_block.at(i + j * n_final_rows) -=   final_chol_block.at(i + k * n_final_rows)
            //                                                         * final_chol_block.at(j + k * n_final_rows);
            //        }
            //    }
            //}
            const size_t m = n_lower_rows;
            const size_t n = n_piv_used - chunk_end;
            const size_t k = chunk_width;
            double * chunk_start_ptr = final_chol_block.data() + n_total_pivots + chunk_start * n_final_rows;
            if ( m * n * k >= min_multadds_for_gemm )
                sgchol::blas::dgemm('N', 'T', m, n, k,
                                    -1.0, chunk_start_ptr, n_final_rows,
                                          chunk_start_ptr - n_total_pivots + chunk_end, n_final_rows,
                                     1.0, chunk_start_ptr + chunk_width * n_final_rows, n_final_rows);
            else
                sgchol::blas::ser::dgemm('N', 'T', m, n, k,
                                         -1.0, chunk_start_ptr, n_final_rows,
                                               chunk_start_ptr - n_total_pivots + chunk_end, n_final_rows,
                                          1.0, chunk_start_ptr + chunk_width * n_final_rows, n_final_rows);
        }
        cols_done = chunk_end;
    }

    // the end of the block, corresponding to unused pivots, is not needed
    final_chol_block.resize(n_piv_used * n_final_rows);

}

} // end namespace sgchol
